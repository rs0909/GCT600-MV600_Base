using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Tools > Poomsae: build the four-cut pose sequence from the Taegeuk 5 clip, render its wall cards, export the
// matcher templates, and add the instructor ghost to the open scene.
public static class PoomsaeMenu
{
    const string Folder = "Assets/Poomsae/Taegeuk5";
    const string ClipPath = Folder + "/Taegeuk05.fbx";
    const string SequencePath = Folder + "/Taegeuk5_FourCut.asset";
    const string CardFolder = Folder + "/Cards";
    const string GhostMaterialPath = "Assets/Poomsae/Materials/InstructorGhost.mat";
    const string CardMaterialPath = "Assets/Poomsae/Materials/PoseCard.mat";
    const string CardModelPath = "Assets/Avatars/TaekwondoBoy/final_taekwondo_boy.fbx";
    const int CardSize = 1024;

    [MenuItem("Tools/Poomsae/Build Taegeuk 5 Four-Cut Sequence")]
    public static void BuildFourCut()
    {
        var seq = AssetDatabase.LoadAssetAtPath<PoomsaeSequence>(SequencePath);
        if (seq == null)
        {
            seq = ScriptableObject.CreateInstance<PoomsaeSequence>();
            seq.clip = LoadClip();
            // Picked from the clip for a four-cut: a strike to the side and the closing ready stance facing
            // the front (easy to hold), then a front kick and a side kick in profile. Strikes to the side
            // and profile kicks read clearly to the wall's 2D webcam; punches straight at it do not.
            seq.poses.Add(new PoomsaeSequence.KeyPose { label = "메주먹 내려치기 (hammer fist)", time = 6.67f, mode = PoomsaeSequence.Mode.Hold, leadIn = 1.0f });
            seq.poses.Add(new PoomsaeSequence.KeyPose { label = "준비서기 (ready stance)", time = 40.10f, mode = PoomsaeSequence.Mode.Hold, leadIn = 1.2f });
            seq.poses.Add(new PoomsaeSequence.KeyPose { label = "앞차기 (front kick)", time = 11.23f, mode = PoomsaeSequence.Mode.Peak, leadIn = 0.8f, followThrough = 0.35f });
            seq.poses.Add(new PoomsaeSequence.KeyPose { label = "옆차기 (side kick)", time = 26.83f, mode = PoomsaeSequence.Mode.Peak, leadIn = 1.0f, followThrough = 0.35f, yawOffset = 90f });
            Directory.CreateDirectory(Folder);
            AssetDatabase.CreateAsset(seq, SequencePath);
        }
        Refresh(seq);
        Selection.activeObject = seq;
    }

    [MenuItem("Tools/Poomsae/Refresh Selected Sequence (Measure + Cards)")]
    static void RefreshSelected()
    {
        if (Selection.activeObject is PoomsaeSequence seq) Refresh(seq);
        else EditorUtility.DisplayDialog("Poomsae", "Select a Poomsae Sequence asset first.", "OK");
    }

    /// <summary>Measure each pose (facing, limb directions in the wall frame) and render its mirrored card.</summary>
    public static void Refresh(PoomsaeSequence seq)
    {
        if (seq.clip == null) seq.clip = LoadClip();
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(CardModelPath);
        Directory.CreateDirectory(CardFolder);
        string name = seq.name;
        using (var r = new PoomsaeRender(model, CardSize, CardSize, new Color(0.93f, 0.91f, 0.87f)))
        {
            Object.DestroyImmediate(r.Render(seq.clip, seq.poses.Count > 0 ? seq.poses[0].time : 0f, false)); // warm-up
            for (int i = 0; i < seq.poses.Count; i++)
            {
                var p = seq.poses[i];
                r.Pose(seq.clip, p.time);
                Animator a = r.Character;
                Vector3 f = Quaternion.Inverse(a.transform.rotation) * PoomsaeMath.BodyForward(a);
                p.clipFacingYaw = Mathf.Atan2(f.x, f.z) * Mathf.Rad2Deg;
                // Wall frame: z toward the wall (the way the visitor faces), x the visitor's right, y up.
                Quaternion toWall = Quaternion.Euler(0f, -(p.clipFacingYaw + p.yawOffset), 0f) * Quaternion.Inverse(a.transform.rotation);
                p.limbDirections = new Vector3[LimbMatcher.Count];
                for (int s = 0; s < LimbMatcher.Count; s++) p.limbDirections[s] = toWall * LimbMatcher.Direction(a, s);

                Texture2D tex = r.Render(seq.clip, p.time, true, p.yawOffset);
                string path = $"{CardFolder}/{name}_{i + 1}.png";
                File.WriteAllBytes(path, tex.EncodeToPNG());
                Object.DestroyImmediate(tex);
                AssetDatabase.ImportAsset(path);
                var ti = (TextureImporter)AssetImporter.GetAtPath(path);
                ti.mipmapEnabled = true;
                ti.maxTextureSize = 1024;
                ti.SaveAndReimport();
                p.card = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
            }
        }
        EditorUtility.SetDirty(seq);
        AssetDatabase.SaveAssets();
        Debug.Log($"[Poomsae] {seq.name}: {seq.poses.Count} poses measured, cards in {CardFolder}.");
    }

    [MenuItem("Tools/Poomsae/Export Matcher Templates (JSON)")]
    static void ExportTemplates()
    {
        var seq = Selection.activeObject as PoomsaeSequence ?? AssetDatabase.LoadAssetAtPath<PoomsaeSequence>(SequencePath);
        if (seq == null) { EditorUtility.DisplayDialog("Poomsae", "Build or select a sequence first.", "OK"); return; }
        string path = Path.ChangeExtension(AssetDatabase.GetAssetPath(seq), null) + "_templates.json";
        File.WriteAllText(path, TemplatesJson(seq), new UTF8Encoding(false));
        AssetDatabase.ImportAsset(path);
        Debug.Log("[Poomsae] Matcher templates written to " + path);
    }

    /// <summary>The pose list for the wall PC's matcher: ten unit limb directions per pose, in the wall frame
    /// (x = visitor's right, y = up, z = toward the wall), in LimbMatcher.Segments order.</summary>
    public static string TemplatesJson(PoomsaeSequence seq)
    {
        string[] names = { "left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm", "left_thigh", "left_shin", "right_thigh", "right_shin", "shoulders_left_to_right", "torso_hips_to_neck" };
        var sb = new StringBuilder();
        sb.Append("{\n  \"frame\": \"x = visitor's right, y = up, z = toward the wall; unit vectors from the first joint to the second\",\n");
        sb.Append("  \"segments\": [").Append(string.Join(", ", names.Select(n => $"\"{n}\""))).Append("],\n  \"poses\": [\n");
        for (int i = 0; i < seq.poses.Count; i++)
        {
            var p = seq.poses[i];
            string dirs = string.Join(", ", p.limbDirections.Select(d => $"[{d.x:F3}, {d.y:F3}, {d.z:F3}]"));
            sb.Append($"    {{ \"shot\": {i + 1}, \"label\": \"{p.label}\", \"mode\": \"{p.mode.ToString().ToLowerInvariant()}\", \"clip_time\": {p.time:F2}, \"card\": \"{(p.card != null ? Path.GetFileName(AssetDatabase.GetAssetPath(p.card)) : "")}\", \"directions\": [{dirs}] }}");
            sb.Append(i < seq.poses.Count - 1 ? ",\n" : "\n");
        }
        sb.Append("  ]\n}\n");
        return sb.ToString();
    }

    [MenuItem("Tools/Poomsae/Add Instructor Ghost To Scene")]
    static void AddGhost()
    {
        var seq = AssetDatabase.LoadAssetAtPath<PoomsaeSequence>(SequencePath);
        if (seq == null) { BuildFourCut(); seq = AssetDatabase.LoadAssetAtPath<PoomsaeSequence>(SequencePath); }
        var body = Object.FindFirstObjectByType<QuestBodyIK>(FindObjectsInactive.Include); // the bodies are inactive until the avatar is picked
        if (body == null) { EditorUtility.DisplayDialog("Poomsae", "No QuestBodyIK (player body) in the open scene.", "OK"); return; }
        var existing = Object.FindFirstObjectByType<InstructorGhost>();
        if (existing != null) { Selection.activeObject = existing; Debug.Log("[Poomsae] The scene already has an InstructorGhost."); return; }

        var playerAnimator = body.GetComponent<Animator>();
        var source = PrefabUtility.GetCorrespondingObjectFromOriginalSource(body.gameObject) ?? AssetDatabase.LoadAssetAtPath<GameObject>(CardModelPath);

        var root = new GameObject("InstructorGhost");
        Undo.RegisterCreatedObjectUndo(root, "Add instructor ghost");
        var model = (GameObject)PrefabUtility.InstantiatePrefab(source);
        model.name = "GhostBody";
        model.transform.SetParent(root.transform, false);
        foreach (var c in model.GetComponents<MonoBehaviour>()) Object.DestroyImmediate(c);

        var ghost = root.AddComponent<InstructorGhost>();
        ghost.sequence = seq;
        ghost.ghost = model.GetComponent<Animator>();
        ghost.ghostMaterial = LoadOrCreateMaterial(GhostMaterialPath, "Poomsae/Ghost");
        ghost.player = playerAnimator;
        ghost.webcamLegs = body.webcamLegs;
        ghost.trackingSpace = body.trackingSpace;
        var wall = GameObject.Find("Wall1");
        if (wall != null) ghost.faceToward = wall.transform;

        // Pose card on the digital wall, to the right of centre, just in front of the wall surface.
        var card = GameObject.CreatePrimitive(PrimitiveType.Quad);
        card.name = "PoseCard";
        Object.DestroyImmediate(card.GetComponent<Collider>());
        Undo.RegisterCreatedObjectUndo(card, "Add pose card");
        if (wall != null)
        {
            card.transform.SetParent(wall.transform.parent, false);
            card.transform.position = wall.transform.TransformPoint(new Vector3(0.33f, 0.12f, 0f)) - wall.transform.forward * 0.02f;
            card.transform.rotation = wall.transform.rotation;
        }
        card.transform.localScale = new Vector3(0.95f, 0.95f, 1f);
        var cardRenderer = card.GetComponent<MeshRenderer>();
        cardRenderer.sharedMaterial = LoadOrCreateMaterial(CardMaterialPath, "Universal Render Pipeline/Unlit");
        cardRenderer.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        var display = card.AddComponent<PoseCardDisplay>();
        display.cardRenderer = cardRenderer;

        var guide = root.AddComponent<PoomsaeGuide>();
        guide.ghost = ghost;
        guide.card = display;

        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeObject = root;
        Debug.Log("[Poomsae] Added InstructorGhost and PoseCard. Enter Play mode to see the four poses; N (or B) skips.");
    }

    static Material LoadOrCreateMaterial(string path, string shader)
    {
        var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (mat != null) return mat;
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        mat = new Material(Shader.Find(shader));
        AssetDatabase.CreateAsset(mat, path);
        return mat;
    }

    static AnimationClip LoadClip() =>
        AssetDatabase.LoadAllAssetsAtPath(ClipPath).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview"));
}
