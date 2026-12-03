using System.IO;
using UnityEditor;
using UnityEngine;

// Off-screen renders of a character posed from a poomsae clip, in Unity's isolated preview scene (the open
// scene is never touched). Used to line the reference snapshots up with clip times and to make the wall pose
// cards. Every render looks at the character from the front: the camera follows the hips' facing, so poses
// that face sideways or away in the form still read from the front, as the visitor at the wall sees them.
public sealed class PoomsaeRender : System.IDisposable
{
    private readonly PreviewRenderUtility preview;
    private readonly GameObject character;
    private readonly Animator animator;
    private readonly int width, height;
    private readonly SkinnedMeshRenderer[] skinned;
    private HumanClipSampler sampler;
    private AnimationClip sampledClip;

    public Animator Character => animator;

    /// <summary>Pose the character at clip time t without rendering.</summary>
    public void Pose(AnimationClip clip, float t)
    {
        if (clip != sampledClip)
        {
            sampler?.Dispose();
            sampler = new HumanClipSampler(clip, animator);
            sampledClip = clip;
        }
        sampler.Sample(t);
    }

    public PoomsaeRender(GameObject characterModel, int width, int height, Color background)
    {
        this.width = width;
        this.height = height;
        preview = new PreviewRenderUtility();
        character = preview.InstantiatePrefabInScene(characterModel);
        animator = character.GetComponent<Animator>();
        if (animator == null) animator = character.AddComponent<Animator>();
        skinned = character.GetComponentsInChildren<SkinnedMeshRenderer>();
        foreach (var smr in skinned)
        {
            // The preview scene is rendered outside the player loop, where skinning would otherwise keep the
            // pose of the first frame.
            smr.forceMatrixRecalculationPerRender = true;
            smr.updateWhenOffscreen = true;
        }

        Camera cam = preview.camera;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = background;
        cam.orthographic = true;
        cam.orthographicSize = 1.15f;
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 20f;

        preview.lights[0].intensity = 1.3f;
        preview.lights[0].transform.rotation = Quaternion.Euler(30f, 150f, 0f);
        preview.lights[1].intensity = 0.6f;
        preview.ambientColor = new Color(0.35f, 0.35f, 0.35f);
    }

    /// <summary>Pose the character at clip time t and render it from the front of its hips.</summary>
    public Texture2D Render(AnimationClip clip, float t, bool mirror, float yawOffset = 0f)
    {
        Pose(clip, t);
        Transform hips = animator.GetBoneTransform(HumanBodyBones.Hips);
        // yawOffset turns the viewpoint around the character: 90 shows a side kick in profile.
        Vector3 facing = Quaternion.Euler(0f, yawOffset, 0f) * PoomsaeMath.BodyForward(animator);
        Vector3 centre = hips.position;
        centre.y = character.transform.position.y + 0.95f;
        Camera cam = preview.camera;
        cam.transform.position = centre + facing * 4f;
        cam.transform.rotation = Quaternion.LookRotation(-facing, Vector3.up);

        preview.BeginStaticPreview(new Rect(0, 0, width, height));
        preview.Render(true);
        Texture2D shot = preview.EndStaticPreview();

        var px = shot.GetPixels32();
        int w = shot.width, h = shot.height;
        for (int i = 0; i < px.Length; i++) px[i].a = 255; // opaque card
        if (mirror)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w / 2; x++)
                {
                    int a = y * w + x, b = y * w + (w - 1 - x);
                    (px[a], px[b]) = (px[b], px[a]);
                }
        var tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
        tex.SetPixels32(px);
        tex.Apply();
        Object.DestroyImmediate(shot);
        return tex;
    }

    public void Dispose()
    {
        sampler?.Dispose();
        preview.Cleanup();
    }

    /// <summary>A grid of front renders every `step` seconds, row by row from the top left, for matching the
    /// reference snapshots to clip times by eye.</summary>
    public static string ContactSheet(GameObject model, AnimationClip clip, float step, int columns, int cell, string outPath)
    {
        int count = Mathf.FloorToInt(clip.length / step) + 1;
        var times = new float[count];
        for (int i = 0; i < count; i++) times[i] = i * step;
        return ContactSheet(model, clip, times, columns, cell, outPath);
    }

    public static string ContactSheet(GameObject model, AnimationClip clip, float[] times, int columns, int cell, string outPath, float[] yaws = null)
    {
        int count = times.Length;
        int rows = Mathf.CeilToInt(count / (float)columns);
        var sheet = new Texture2D(columns * cell, rows * cell, TextureFormat.RGBA32, false);
        var fill = new Color32[sheet.width * sheet.height];
        for (int i = 0; i < fill.Length; i++) fill[i] = new Color32(40, 40, 40, 255);
        sheet.SetPixels32(fill);
        using (var r = new PoomsaeRender(model, cell, cell, new Color(0.85f, 0.85f, 0.85f)))
        {
            Object.DestroyImmediate(r.Render(clip, times[0], false)); // warm-up: the first render skins the rest pose
            for (int i = 0; i < count; i++)
            {
                Texture2D t = r.Render(clip, times[i], false, yaws != null ? yaws[i] : 0f);
                int cx = i % columns, cy = rows - 1 - i / columns;
                sheet.SetPixels(cx * cell, cy * cell, Mathf.Min(cell, t.width), Mathf.Min(cell, t.height), t.GetPixels(0, 0, Mathf.Min(cell, t.width), Mathf.Min(cell, t.height)));
                Object.DestroyImmediate(t);
            }
        }
        sheet.Apply();
        File.WriteAllBytes(outPath, sheet.EncodeToPNG());
        Object.DestroyImmediate(sheet);
        return $"{count} frames, {columns}x{rows}";
    }
}
