using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace Darkroom.EditorTools
{
    /// <summary>
    /// Draws the panels with made-up content and saves a picture, to check how they look
    /// without putting a headset on:
    ///
    ///   DARKROOM_OUT=/some/folder Unity -batchmode -projectPath app \
    ///       -executeMethod Darkroom.EditorTools.PanelPreview.Run
    ///
    /// DARKROOM_CHINESE=1 writes them in Chinese. The picture is panels.png.
    /// </summary>
    public static class PanelPreview
    {
        public static void Run()
        {
            string folder = System.Environment.GetEnvironmentVariable("DARKROOM_OUT");
            if (string.IsNullOrEmpty(folder)) folder = Path.Combine(Application.dataPath, "..", "Logs");
            bool chinese = System.Environment.GetEnvironmentVariable("DARKROOM_CHINESE") == "1";
            string Say(string english, string other) => chinese ? other : english;
            var shader = AssetDatabase.LoadAssetAtPath<Shader>("Assets/Darkroom/Panel.shader");
            var made = new List<GameObject>();

            Panel Make(float x, float width, string title, List<Panel.Row> rows, string footer)
            {
                var holder = new GameObject("Preview panel");
                made.Add(holder);
                holder.transform.position = new Vector3(x, 0f, 1f);
                var panel = holder.AddComponent<Panel>();
                var fields = new SerializedObject(panel);
                fields.FindProperty("shader").objectReferenceValue = shader;
                fields.FindProperty("width").floatValue = width;
                fields.ApplyModifiedPropertiesWithoutUndo();
                panel.Show(title, rows, footer);
                return panel;
            }

            Make(-1.42f, 0.56f, Say("Finish the scan?", "结束扫描?"), new List<Panel.Row>
            {
                Panel.Row.Button(Say("Cancel", "取消")),
                Panel.Row.Button(Say("Confirm", "确认"), "", selected: true),
            }, Say("86 photos taken. They will be sent and trained.\nPoint and pull the trigger\nNo answer in 9 s is a no",
                "已拍 86 张照片,将发送并开始训练。\n指向并扣扳机选择\n9 秒内不回答视为取消"));

            Make(-0.86f, 0.46f, Say("Scanning", "正在扫描"), new List<Panel.Row>
            {
                Panel.Row.Text("86", Say("photos", "张照片"), large: true),
                Panel.Row.Bar(86f / 240f),
                Panel.Row.Text(Say("Sent to the server", "已发到服务器"), "61"),
            }, Say("Move slowly around things\nTrigger: finish", "绕着物体慢慢移动\n扳机:结束"));

            Make(-0.33f, 0.46f, Say("Training", "正在训练"), new List<Panel.Row>
            {
                Panel.Row.Text("3,240", Say("of 7,000 steps", "/ 7,000 步"), large: true),
                Panel.Row.Bar(3240f / 7000f),
                Panel.Row.Text(Say("Gaussians", "高斯数量"), "300,000"),
                Panel.Row.Text("PSNR", "16.1 dB"),
                Panel.Row.Text(Say("Showing", "当前显示"), Say("Reconstruction", "重建结果")),
                Panel.Row.Text("72 / 72 fps", "GPU 9.8 ms", dim: true),
            }, Say("B/Y: real room or reconstruction\nMenu button: menu", "B/Y:真实房间 / 重建\n菜单键:菜单"));

            Make(0.25f, 0.56f, "Darkroom", new List<Panel.Row>
            {
                Panel.Row.Button(Say("Scan this place", "扫描这里")),
                Panel.Row.Button(Say("Show the real room", "显示真实房间"), "", selected: true),
                Panel.Row.Button(Say("Table-top hologram", "桌面全息"), Say("off", "关")),
                Panel.Row.Button(Say("Reset", "重置")),
                Panel.Row.Button(Say("Connection", "连接"), Say("connected, 240 ms", "已连接,240 毫秒")),
                Panel.Row.Button(Say("Settings", "设置"), ">"),
                Panel.Row.Button(Say("Leave Darkroom", "退出 Darkroom")),
                Panel.Row.Button(Say("Close this menu", "关闭菜单")),
            }, Say("Point and pull the trigger\nMenu button: close", "指向并扣扳机选择\n菜单键:关闭"));

            Make(0.88f, 0.56f, Say("Settings", "设置"), new List<Panel.Row>
            {
                Panel.Row.Button(Say("Training steps", "训练步数"), "7,000"),
                Panel.Row.Button(Say("Gaussians at most", "高斯上限"), "300,000", selected: true),
                Panel.Row.Button(Say("Photos in a scan", "每次扫描的照片"), "240"),
                Panel.Row.Button(Say("Picture sharpness", "画面清晰度"), "70%"),
                Panel.Row.Button(Say("Frame rate and timings", "帧率和耗时"), Say("off", "关")),
                Panel.Row.Button(Say("Language", "语言"), chinese ? "中文" : "English"),
                Panel.Row.Button(Say("Back", "返回"), "", dim: false),
            }, Say("Steps, Gaussians and photos apply to the next scan", "步数、高斯上限和照片数在下一次扫描生效"));

            // A lit, textured backdrop stands in for the real room behind the panels.
            var wall = GameObject.CreatePrimitive(PrimitiveType.Quad);
            made.Add(wall);
            wall.transform.position = new Vector3(0f, 0f, 2f);
            wall.transform.localScale = new Vector3(6f, 3f, 1f);
            var checker = new Texture2D(16, 8) { filterMode = FilterMode.Point };
            for (int y = 0; y < 8; y++)
            {
                for (int x = 0; x < 16; x++)
                {
                    checker.SetPixel(x, y, (x + y) % 2 == 0 ? new Color(0.75f, 0.72f, 0.66f) : new Color(0.35f, 0.5f, 0.6f));
                }
            }
            checker.Apply();
            var wallMaterial = new Material(Shader.Find("Unlit/Texture")) { mainTexture = checker };
            wall.GetComponent<MeshRenderer>().sharedMaterial = wallMaterial;

            var cameraObject = new GameObject("Preview camera");
            made.Add(cameraObject);
            var camera = cameraObject.AddComponent<Camera>();
            camera.orthographic = true;
            camera.orthographicSize = 0.36f;
            camera.transform.position = new Vector3(-0.27f, 0f, 0f);
            camera.aspect = 2960f / 700f;
            camera.nearClipPlane = 0.05f;
            camera.farClipPlane = 10f;
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = Color.gray;
            var target = new RenderTexture(2960, 700, 24, RenderTextureFormat.ARGB32);
            camera.targetTexture = target;
            camera.Render();
            camera.Render(); // the first draw fills the font's texture; the second uses it

            RenderTexture.active = target;
            var picture = new Texture2D(target.width, target.height, TextureFormat.RGB24, false);
            picture.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
            picture.Apply();
            RenderTexture.active = null;
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(Path.Combine(folder, "panels.png"), picture.EncodeToPNG());
            Debug.Log($"[preview] wrote {Path.Combine(folder, "panels.png")}");
            camera.targetTexture = null;
            foreach (GameObject item in made) Object.DestroyImmediate(item);
            EditorApplication.Exit(0);
        }
    }
}
