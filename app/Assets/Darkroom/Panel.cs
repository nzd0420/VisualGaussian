using System.Collections.Generic;
using UnityEngine;

namespace Darkroom
{
    /// <summary>
    /// A panel of text on a dark rounded background: a title, some rows, a footer. A row is
    /// a line of text with a value at its right, a button that a pointer can pick, or a
    /// progress bar. The panel is built from a few quads and text meshes in its own plane
    /// (x right, y up, read from the -z side), sized in metres for reading at arm's length
    /// to a metre; scale the object for anything else.
    /// </summary>
    public sealed class Panel : MonoBehaviour
    {
        public struct Row
        {
            public string label, value;
            public bool button;      // can be pointed at and picked
            public bool selected;    // the button the pointer is on
            public bool dim;         // said, but not available now
            public bool large;       // the panel's main line
            public float progress;   // 0..1 draws a bar under the text; negative, none

            public static Row Text(string label, string value = "", bool large = false, bool dim = false)
                => new Row { label = label, value = value, large = large, dim = dim, progress = -1f };

            public static Row Button(string label, string value = "", bool selected = false, bool dim = false)
                => new Row { label = label, value = value, button = true, selected = selected, dim = dim, progress = -1f };

            public static Row Bar(float progress) => new Row { label = "", value = "", progress = Mathf.Clamp01(progress) };
        }

        const float Padding = 0.028f, RowHeight = 0.05f, LargeHeight = 0.072f, BarHeight = 0.03f;
        const float TitleHeight = 0.056f, FooterLine = 0.03f, Corner = 0.022f;
        const int FontSize = 64;

        static readonly Color Background = new Color(0.04f, 0.047f, 0.067f, 0.9f);
        static readonly Color Accent = new Color(0.49f, 0.95f, 0.78f);
        static readonly Color Ink = new Color(0.93f, 0.945f, 0.965f);
        static readonly Color Faint = new Color(0.55f, 0.585f, 0.65f);
        static readonly int ColorId = Shader.PropertyToID("_Color");
        static readonly int SizeId = Shader.PropertyToID("_Size");
        static readonly int RadiusId = Shader.PropertyToID("_Radius");

        [SerializeField] Shader shader;
        [SerializeField] float width = 0.52f;
        [SerializeField] int order; // panels with a higher number are drawn over lower ones

        readonly List<(float top, float bottom, int row)> buttons = new List<(float, float, int)>();
        readonly List<MeshRenderer> quads = new List<MeshRenderer>();
        readonly List<TextMesh> texts = new List<TextMesh>();
        MaterialPropertyBlock block;
        Material quadMaterial, textMaterial;
        Font font;
        Mesh quad;
        int usedQuads, usedTexts;

        public float Width => width;
        public float Height { get; private set; }

        void Ready()
        {
            if (block != null) return;
            block = new MaterialPropertyBlock();
            if (shader == null) shader = Shader.Find("Darkroom/Panel");
            quadMaterial = new Material(shader) { hideFlags = HideFlags.HideAndDontSave, enableInstancing = true };
            font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            // The font's own material, drawn after the panel's quads.
            textMaterial = new Material(font.material) { hideFlags = HideFlags.HideAndDontSave, renderQueue = 3600 };
            quad = Resources.GetBuiltinResource<Mesh>("Quad.fbx");
        }

        /// <summary>Lay the panel out afresh with this content. Cheap enough for every frame.</summary>
        public void Show(string title, IList<Row> rows, string footer = "")
        {
            Ready();
            usedQuads = usedTexts = 0;
            buttons.Clear();
            string[] footerLines = string.IsNullOrEmpty(footer) ? new string[0] : footer.Split('\n');
            float height = Padding + TitleHeight;
            foreach (Row row in rows) height += HeightOf(row);
            height += footerLines.Length > 0 ? 0.012f + footerLines.Length * FooterLine : 0f;
            height += Padding;
            Height = height;

            float left = -width / 2f + Padding, right = width / 2f - Padding, y = height / 2f - Padding;
            float inner = width - 2f * Padding;
            Quad(Vector2.zero, new Vector2(width, height), Background, Corner, 0);
            Write(title, new Vector2(left, y - TitleHeight * 0.45f), 0.031f, Faint, TextAnchor.MiddleLeft, inner);
            y -= TitleHeight;
            for (int i = 0; i < rows.Count; i++)
            {
                Row row = rows[i];
                float h = HeightOf(row), middle = y - h / 2f;
                if (row.progress >= 0f)
                {
                    float track = width - 2f * Padding, bar = 0.012f;
                    Quad(new Vector2(0f, middle), new Vector2(track, bar), new Color(1f, 1f, 1f, 0.12f), bar / 2f, 1);
                    float filled = Mathf.Max(bar, track * row.progress);
                    Quad(new Vector2(left + filled / 2f, middle), new Vector2(filled, bar), Accent, bar / 2f, 2);
                }
                else
                {
                    if (row.button)
                    {
                        Color fill = row.selected ? new Color(Accent.r, Accent.g, Accent.b, 0.3f)
                            : new Color(1f, 1f, 1f, 0.07f);
                        Quad(new Vector2(0f, middle), new Vector2(width - Padding, h - 0.008f), fill, 0.012f, 1);
                        if (!row.dim) buttons.Add((y, y - h, i));
                    }
                    Color ink = row.dim ? Faint : row.selected ? Color.white : Ink;
                    float size = row.large ? 0.05f : 0.026f;
                    float inset = row.button ? 0.014f : 0f;
                    // The value takes what it needs, up to a little over half the row; the
                    // label has the rest. Neither ever runs into the other.
                    float room = inner - 2f * inset, taken = 0f;
                    if (!string.IsNullOrEmpty(row.value))
                    {
                        taken = Write(row.value, new Vector2(right - inset, middle), row.large ? 0.03f : 0.026f,
                            row.dim ? Faint : Accent, TextAnchor.MiddleRight, room * 0.58f) + 0.02f;
                    }
                    Write(row.label, new Vector2(left + inset, middle), size, ink, TextAnchor.MiddleLeft, room - taken);
                }
                y -= h;
            }
            y -= 0.012f;
            foreach (string line in footerLines)
            {
                Write(line, new Vector2(left, y - FooterLine / 2f), 0.02f, Faint, TextAnchor.MiddleLeft, inner);
                y -= FooterLine;
            }
            for (int i = usedQuads; i < quads.Count; i++) quads[i].enabled = false;
            for (int i = usedTexts; i < texts.Count; i++) texts[i].GetComponent<MeshRenderer>().enabled = false;
        }

        /// <summary>Show nothing, until the next Show.</summary>
        public void Hide()
        {
            foreach (MeshRenderer quad in quads) quad.enabled = false;
            foreach (TextMesh text in texts) text.GetComponent<MeshRenderer>().enabled = false;
        }

        static float HeightOf(Row row) => row.progress >= 0f ? BarHeight : row.large ? LargeHeight : RowHeight;

        /// <summary>
        /// The button a ray lands on: its index in the rows last shown, or -1. `hit` is
        /// where the ray meets the panel's plane, if it does at all.
        /// </summary>
        public int RowAt(Ray ray, out Vector3 hit, out bool onPanel)
        {
            hit = ray.origin;
            onPanel = false;
            Vector3 origin = transform.InverseTransformPoint(ray.origin);
            Vector3 direction = transform.InverseTransformDirection(ray.direction);
            if (Mathf.Abs(direction.z) < 1e-5f) return -1;
            float along = -origin.z / direction.z;
            if (along <= 0f) return -1;
            Vector3 local = origin + direction * along;
            hit = transform.TransformPoint(local);
            onPanel = Mathf.Abs(local.x) <= width / 2f && Mathf.Abs(local.y) <= Height / 2f;
            if (!onPanel) return -1;
            foreach (var (top, bottom, row) in buttons)
            {
                if (local.y <= top && local.y > bottom) return row;
            }
            return -1;
        }

        void Quad(Vector2 centre, Vector2 size, Color colour, float radius, int layer)
        {
            if (usedQuads == quads.Count)
            {
                var made = new GameObject("Quad") { hideFlags = HideFlags.DontSave };
                made.transform.SetParent(transform, false);
                made.AddComponent<MeshFilter>().sharedMesh = quad;
                var renderer = made.AddComponent<MeshRenderer>();
                renderer.sharedMaterial = quadMaterial;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderer.receiveShadows = false;
                quads.Add(renderer);
            }
            MeshRenderer drawn = quads[usedQuads++];
            drawn.enabled = true;
            drawn.sortingOrder = order * 10 + layer;
            drawn.transform.localPosition = new Vector3(centre.x, centre.y, -0.0005f * layer);
            drawn.transform.localScale = new Vector3(size.x, size.y, 1f);
            block.SetColor(ColorId, colour);
            block.SetVector(SizeId, new Vector4(size.x, size.y, 0f, 0f));
            block.SetFloat(RadiusId, radius);
            drawn.SetPropertyBlock(block);
        }

        // How wide some words come out at a size, in metres.
        float WidthOf(string words, float size)
        {
            font.RequestCharactersInTexture(words, FontSize);
            float pixels = 0f;
            foreach (char letter in words)
            {
                if (font.GetCharacterInfo(letter, out CharacterInfo info, FontSize)) pixels += info.advance;
                else pixels += FontSize; // not in this font: assume a full square, as CJK is
            }
            return pixels * size / FontSize;
        }

        // `size` is roughly the height of a capital letter's line, in metres. Words too wide
        // for `room` are drawn smaller, down to three quarters, and past that cut short.
        // Returns the width they took.
        float Write(string words, Vector2 at, float size, Color colour, TextAnchor anchor, float room)
        {
            words = words ?? "";
            float wide = WidthOf(words, size);
            if (wide > room && room > 0f)
            {
                float shrink = Mathf.Max(0.75f, room / wide);
                size *= shrink;
                wide *= shrink;
                while (wide > room && words.Length > 2)
                {
                    words = words.Substring(0, words.Length - 2) + "…";
                    wide = WidthOf(words, size);
                }
            }
            if (usedTexts == texts.Count)
            {
                var made = new GameObject("Text") { hideFlags = HideFlags.DontSave };
                made.transform.SetParent(transform, false);
                var text = made.AddComponent<TextMesh>();
                text.font = font;
                text.fontSize = FontSize;
                text.richText = false;
                var renderer = made.GetComponent<MeshRenderer>();
                renderer.sharedMaterial = textMaterial;
                renderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                renderer.receiveShadows = false;
                texts.Add(text);
            }
            TextMesh mesh = texts[usedTexts++];
            var drawn = mesh.GetComponent<MeshRenderer>();
            drawn.enabled = true;
            drawn.sortingOrder = order * 10 + 5;
            mesh.transform.localPosition = new Vector3(at.x, at.y, -0.003f);
            mesh.characterSize = size * 10f / FontSize;
            mesh.anchor = anchor;
            mesh.alignment = anchor == TextAnchor.MiddleRight ? TextAlignment.Right : TextAlignment.Left;
            mesh.color = colour;
            if (mesh.text != words) mesh.text = words;
            return wide;
        }

        void OnDestroy()
        {
            if (quadMaterial != null) DestroyImmediate(quadMaterial);
            if (textMaterial != null) DestroyImmediate(textMaterial);
        }
    }
}
