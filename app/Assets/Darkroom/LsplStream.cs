using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Networking;

namespace Darkroom
{
    /// <summary>The JSON header of one stream message (see message() in live_server.py).</summary>
    [Serializable]
    public class FrameHeader
    {
        public int run, seq, step, gaussians, bytes;
        public float psnr, loss, elapsed;
        public bool reset;

        /// <summary>How the centres are written: absent, as three 16-bit floats; else a
        /// corner (x, y, z) and a step, the centre being corner + step x three unsigned
        /// 16-bit whole numbers. A scene that goes on for tens of metres is then as exact
        /// at its far end as where the scan started.</summary>
        public float[] centres;

        public Vector4 Fixed => centres != null && centres.Length == 4
            ? new Vector4(centres[0], centres[1], centres[2], centres[3]) : Vector4.zero;
    }

    /// <summary>
    /// Follows the training server's frame stream (GET /api/stream) and keeps the newest
    /// frame ready for the renderer.
    ///
    /// The stream is a sequence of messages: `LSPL`, a u32 header length, a JSON header,
    /// then `bytes` of payload. A payload is the change since the previous frame: deflated,
    /// 16 byte-columns of `gaussians` values each, added (mod 256) onto the rows held.
    /// Inflating and adding happen on a worker thread; the main thread only copies the
    /// finished rows. Each frame taken is acknowledged, which is what the server paces by.
    /// </summary>
    public sealed class LsplStream : IDisposable
    {
        readonly string baseUrl, token, viewer;
        readonly BlockingCollection<(FrameHeader header, byte[] payload)> inbox =
            new BlockingCollection<(FrameHeader, byte[])>();
        readonly Thread worker;
        readonly List<UnityWebRequest> acks = new List<UnityWebRequest>();
        UnityWebRequest request;
        float retryAt;

        // Bytes received and not yet parsed into messages (main thread).
        byte[] pending = new byte[1 << 20];
        int pendingLength;

        // The frame being built (worker thread).
        byte[] rows = new byte[0], planes = new byte[0];
        int shown;

        // The newest finished frame, for the main thread.
        readonly object gate = new object();
        byte[] ready = new byte[0];
        FrameHeader readyHeader;
        bool readyRestart;
        int readyVersion, takenVersion;

        public long BytesReceived { get; private set; }
        public int FramesReceived { get; private set; }
        public float DecodeMs { get; private set; } // the last frame's inflate and add
        public string Error { get; private set; } = "";

        public LsplStream(string baseUrl, string token)
        {
            this.baseUrl = baseUrl.TrimEnd('/');
            this.token = token ?? "";
            viewer = "app" + Guid.NewGuid().ToString("N").Substring(0, 8);
            worker = new Thread(Decode) { IsBackground = true, Name = "LSPL decode" };
            worker.Start();
        }

        /// <summary>A request to the server, carrying the access token.</summary>
        public UnityWebRequest Request(string path, string method = "GET", byte[] body = null,
            string contentType = "application/json")
        {
            var made = new UnityWebRequest(baseUrl + path, method);
            if (body != null)
            {
                made.uploadHandler = new UploadHandlerRaw(body) { contentType = contentType };
            }
            if (token.Length > 0) made.SetRequestHeader("Authorization", "Bearer " + token);
            return made;
        }

        /// <summary>Call every frame on the main thread: keeps the connection up.</summary>
        public void Tick()
        {
            for (int i = acks.Count - 1; i >= 0; i--)
            {
                if (!acks[i].isDone) continue;
                acks[i].Dispose();
                acks.RemoveAt(i);
            }
            if (request != null && request.isDone)
            {
                Error = request.result == UnityWebRequest.Result.Success
                    ? "stream closed" : $"{request.responseCode} {request.error}";
                request.Dispose();
                request = null;
                retryAt = Time.realtimeSinceStartup + 1f;
            }
            if (request == null && Time.realtimeSinceStartup >= retryAt)
            {
                pendingLength = 0;
                // Positions in a box, where the server has one: see FrameHeader.centres.
                request = Request($"/api/stream?id={viewer}&centres=box");
                request.downloadHandler = new Sink(Receive);
                request.SendWebRequest();
            }
        }

        /// <summary>
        /// If a frame newer than the last one taken is ready, put it in `cloud` and
        /// acknowledge it. Frames that arrived in between are skipped.
        /// </summary>
        public bool TryTake(SplatCloud cloud, out FrameHeader header)
        {
            lock (gate)
            {
                header = readyHeader;
                if (readyVersion == takenVersion || header == null) return false;
                takenVersion = readyVersion;
                cloud.SetFrame(ready, header.gaussians, readyRestart, header.Fixed);
                readyRestart = false;
            }
            var ack = Request($"/api/ack?id={viewer}&run={header.run}&seq={header.seq}", "POST");
            ack.downloadHandler = new DownloadHandlerBuffer();
            ack.SendWebRequest();
            acks.Add(ack);
            return true;
        }

        // ---- main thread: split the byte stream into messages

        void Receive(byte[] data, int length)
        {
            Error = ""; // the server is answering
            BytesReceived += length;
            if (pendingLength + length > pending.Length)
            {
                Array.Resize(ref pending, Mathf.NextPowerOfTwo(pendingLength + length));
            }
            Buffer.BlockCopy(data, 0, pending, pendingLength, length);
            pendingLength += length;
            int at = 0;
            while (pendingLength - at >= 8)
            {
                if (pending[at] != 'L' || pending[at + 1] != 'S' || pending[at + 2] != 'P'
                    || pending[at + 3] != 'L')
                {
                    Error = "not an LSPL stream";
                    request?.Abort();
                    return;
                }
                int headerLength = BitConverter.ToInt32(pending, at + 4);
                if (pendingLength - at < 8 + headerLength) break;
                var header = JsonUtility.FromJson<FrameHeader>(
                    Encoding.UTF8.GetString(pending, at + 8, headerLength));
                int total = 8 + headerLength + header.bytes;
                if (pendingLength - at < total) break;
                if (header.bytes > 0) // a header alone is a heartbeat
                {
                    var payload = new byte[header.bytes];
                    Buffer.BlockCopy(pending, at + 8 + headerLength, payload, 0, header.bytes);
                    inbox.Add((header, payload));
                    FramesReceived++;
                }
                at += total;
            }
            if (at > 0)
            {
                Buffer.BlockCopy(pending, at, pending, 0, pendingLength - at);
                pendingLength -= at;
            }
        }

        sealed class Sink : DownloadHandlerScript
        {
            readonly Action<byte[], int> received;

            public Sink(Action<byte[], int> received) : base(new byte[1 << 16])
            {
                this.received = received;
            }

            protected override bool ReceiveData(byte[] data, int dataLength)
            {
                received(data, dataLength);
                return true;
            }
        }

        // ---- worker thread: turn each payload into the frame's rows

        void Decode()
        {
            var clock = new System.Diagnostics.Stopwatch();
            try
            {
                foreach (var (header, payload) in inbox.GetConsumingEnumerable())
                {
                    clock.Restart();
                    int count = header.gaussians, size = count * 16;
                    if (planes.Length < size) planes = new byte[Mathf.NextPowerOfTwo(size)];
                    if (rows.Length < size) Array.Resize(ref rows, Mathf.NextPowerOfTwo(size));
                    // zlib: a 2-byte header, the deflate stream, then a checksum.
                    using (var inflate = new DeflateStream(
                        new MemoryStream(payload, 2, payload.Length - 2), CompressionMode.Decompress))
                    {
                        int have = 0;
                        while (have < size)
                        {
                            int read = inflate.Read(planes, have, size - have);
                            if (read <= 0) break;
                            have += read;
                        }
                        if (have != size) continue; // a damaged frame: wait for the next
                    }
                    if (header.reset) shown = 0;
                    if (count > shown) Array.Clear(rows, shown * 16, (count - shown) * 16);
                    for (int column = 0; column < 16; column++)
                    {
                        int from = column * count;
                        for (int i = 0, to = column; i < count; i++, to += 16)
                        {
                            rows[to] += planes[from + i];
                        }
                    }
                    shown = count;
                    lock (gate)
                    {
                        if (ready.Length < size) ready = new byte[rows.Length];
                        Buffer.BlockCopy(rows, 0, ready, 0, size);
                        readyHeader = header;
                        readyRestart |= header.reset;
                        readyVersion++;
                    }
                    DecodeMs = (float)clock.Elapsed.TotalMilliseconds;
                }
            }
            catch (ThreadAbortException)
            {
            }
        }

        public void Dispose()
        {
            inbox.CompleteAdding();
            request?.Abort();
            request?.Dispose();
            foreach (var ack in acks) ack.Dispose();
            worker.Join(500);
        }
    }
}
