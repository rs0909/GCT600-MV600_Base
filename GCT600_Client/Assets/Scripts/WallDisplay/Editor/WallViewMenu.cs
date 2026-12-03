using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// AvatarWallDisplay scene:
//   Add Virtual Webcam View         the screen shows the room from the real webcam's spot, mirrored, guide left
//                                   and A/B board right (WallVirtualWebcam)
//   Add Both Participants' Avatars  avatar A and a new avatar B driven by the booth's per-slot pose ports
//                                   (WallSlotAvatar; booth config "pose_slot_ports": A 5056, B 5057)
//   Show Instructor Demos In Corners  each participant's instructor clip of their current move, small, in the top
//                                   corner on their side, instead of the pose panels
public static class WallViewMenu
{
    const string AvatarPath = "Assets/Avatars/Student.fbx";

    [MenuItem("GCT600/Wall/Add Virtual Webcam View")]
    static void AddVirtualWebcam()
    {
        if (Object.FindFirstObjectByType<WallVirtualWebcam>() != null)
        {
            EditorUtility.DisplayDialog("Wall", "The scene already has a WallVirtualWebcam.", "OK");
            return;
        }
        var go = new GameObject("VirtualWebcamView");
        Undo.RegisterCreatedObjectUndo(go, "Virtual webcam view");
        var view = go.AddComponent<WallVirtualWebcam>();
        view.displayOrigin = Object.FindFirstObjectByType<CalibratedDisplayOrigin>();
        view.guide = Object.FindFirstObjectByType<PhotoBoothGuide>(FindObjectsInactive.Include);
        view.board = Object.FindFirstObjectByType<PhotoChoiceBoard>(FindObjectsInactive.Include);
        view.blankCamera = Camera.main;
        EditorSceneManager.MarkSceneDirty(go.scene);
        Selection.activeGameObject = go;
        Debug.Log($"[Wall] Virtual webcam: origin {(view.displayOrigin != null ? view.displayOrigin.name : "MISSING")}, " +
                  $"guide {(view.guide != null ? view.guide.name : "none")}, board {(view.board != null ? view.board.name : "none")}, " +
                  $"display camera {(view.blankCamera != null ? view.blankCamera.name : "none")}. Save the scene.");
    }

    [MenuItem("GCT600/Wall/Add Both Participants' Avatars")]
    static void AddSlotAvatars()
    {
        var scene = EditorSceneManager.GetActiveScene();
        HeadPoseReceiver headA = HeadOf("Person_A"), headB = HeadOf("Person_B");
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        var roots = Object.FindObjectsByType<HybridAvatarRoot>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        var avatarA = roots.FirstOrDefault(r => r.headReceiver == headA) ?? roots.FirstOrDefault();
        if (avatarA == null || headA == null || headB == null)
        {
            EditorUtility.DisplayDialog("Wall", "Needs the Mixamo avatar with HybridAvatarRoot and Person_A / Person_B " +
                                        "head receivers (this scene's setup).", "OK");
            return;
        }
        if (roots.Any(r => r != avatarA && r.headReceiver == headB))
        {
            EditorUtility.DisplayDialog("Wall", "Avatar B already exists.", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Both participants' avatars");
        int group = Undo.GetCurrentGroup();

        var retargeterA = avatarA.GetComponent<MixamoRetargeter>();
        LinkSlot(avatarA.gameObject, "A", 5056, retargeterA, avatarA, streamManager);

        var model = AssetDatabase.LoadAssetAtPath<GameObject>(AvatarPath);
        var avatarB = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
        avatarB.name = "MixamoAvatar_B";
        avatarB.transform.SetPositionAndRotation(avatarA.transform.position + Vector3.right, avatarA.transform.rotation);
        avatarB.transform.localScale = avatarA.transform.localScale;
        Undo.RegisterCreatedObjectUndo(avatarB, "Avatar B");
        var retargeterB = avatarB.AddComponent<MixamoRetargeter>();
        if (retargeterA != null)
        {
            retargeterB.mirrorX = retargeterA.mirrorX;
            retargeterB.smoothing = retargeterA.smoothing;
        }
        var rootB = avatarB.AddComponent<HybridAvatarRoot>();
        rootB.animator = avatarB.GetComponent<Animator>();
        rootB.headReceiver = headB;
        rootB.headOffset = avatarA.headOffset;
        LinkSlot(avatarB, "B", 5057, retargeterB, rootB, streamManager);

        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        Selection.activeGameObject = avatarB;
        Debug.Log($"[Wall] {avatarA.name} reads slot A (5056), {avatarB.name} slot B (5057); each stands at its " +
                  "Quest head and hides without it. Booth config: \"pose_slot_ports\": {\"A\": 5056, \"B\": 5057}. Save the scene.");
    }

    // Each participant as the character they picked on the headset (WallAvatarChoice, relay "avatar-A"/"avatar-B"):
    // a boy and a girl per slot, set up like the slot avatars above (pose from the slot port, standing at that Quest's
    // head). The Student avatars and the Meta remote avatars are turned off (kept in the scene).
    const string BoyPath = "Assets/Avatars/TaekwondoBoy/final_taekwondo_boy.fbx";
    const string GirlPath = "Assets/Avatars/TaekwondoGirl/final_taekwondo_girl.fbx";

    [MenuItem("GCT600/Wall/Use Picked Avatars (Boy - Girl)")]
    static void UsePickedAvatars()
    {
        var scene = EditorSceneManager.GetActiveScene();
        if (Object.FindFirstObjectByType<WallAvatarChoice>(FindObjectsInactive.Include) != null)
        {
            EditorUtility.DisplayDialog("Wall", "The scene already has WallAvatarChoice. Delete the Wall_*_Choice objects " +
                                        "and their avatars to rebuild.", "OK");
            return;
        }
        HeadPoseReceiver headA = HeadOf("Person_A"), headB = HeadOf("Person_B");
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        var roots = Object.FindObjectsByType<HybridAvatarRoot>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        var template = roots.FirstOrDefault(r => r.headReceiver == headA) ?? roots.FirstOrDefault();
        var boy = AssetDatabase.LoadAssetAtPath<GameObject>(BoyPath);
        var girl = AssetDatabase.LoadAssetAtPath<GameObject>(GirlPath);
        if (headA == null || headB == null || boy == null || girl == null)
        {
            EditorUtility.DisplayDialog("Wall", "Needs Person_A / Person_B head receivers and the taekwondo boy and girl " +
                                        $"({BoyPath}, {GirlPath}).", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Picked avatars on the wall");
        int group = Undo.GetCurrentGroup();
        var templateRetargeter = template != null ? template.GetComponent<MixamoRetargeter>() : null;
        var log = new System.Text.StringBuilder("[Wall] Picked avatars:\n");

        foreach (var (slot, port, head) in new[] { ("A", 5056, headA), ("B", 5057, headB) })
        {
            var choiceGo = new GameObject($"Wall_{slot}_Choice");
            Undo.RegisterCreatedObjectUndo(choiceGo, "Avatar choice " + slot);
            var choice = choiceGo.AddComponent<WallAvatarChoice>();
            choice.slot = slot;
            var list = new System.Collections.Generic.List<WallAvatarChoice.Candidate>();
            foreach (var (id, model) in new[] { ("boy", boy), ("girl", girl) })
            {
                var avatar = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
                avatar.name = $"Wall_{slot}_{id}";
                if (template != null)
                    avatar.transform.SetPositionAndRotation(template.transform.position, template.transform.rotation);
                Undo.RegisterCreatedObjectUndo(avatar, avatar.name);
                var retargeter = avatar.AddComponent<MixamoRetargeter>();
                if (templateRetargeter != null)
                {
                    retargeter.mirrorX = templateRetargeter.mirrorX;
                    retargeter.smoothing = templateRetargeter.smoothing;
                }
                var root = avatar.AddComponent<HybridAvatarRoot>();
                root.animator = avatar.GetComponent<Animator>();
                root.headReceiver = head;
                if (template != null) root.headOffset = template.headOffset;
                LinkSlot(avatar, slot, port, retargeter, root, streamManager);
                avatar.SetActive(false); // WallAvatarChoice turns the picked one on
                list.Add(new WallAvatarChoice.Candidate { id = id, avatar = avatar });
            }
            choice.candidates = list.ToArray();
            log.AppendLine($"- slot {slot}: Wall_{slot}_boy / Wall_{slot}_girl, pose port {port}, head {head.name}");
        }

        // The old participant avatars would stand in the same places.
        foreach (var r in roots)
        {
            Undo.RecordObject(r.gameObject, "Old avatar off");
            r.gameObject.SetActive(false);
            log.AppendLine($"- turned off {r.name}");
        }
        foreach (var name in new[] { "RemoteAvatar_A", "RemoteAvatar_B" })
        {
            var go = GameObject.Find(name);
            if (go == null) continue;
            Undo.RecordObject(go, "Meta avatar off");
            go.SetActive(false);
            log.AppendLine($"- turned off {name} (Meta avatar)");
        }
        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        log.Append("Save the scene. The Quests publish their picks on relay avatar-A / avatar-B.");
        Debug.Log(log.ToString());
    }

    // The digital wall for the booth: each participant's current pose in the top corners (slot A left, B right,
    // small), the souvenir QR codes on screen, the Quest heads on the channels the headsets send ("head-A"/"head-B"),
    // the relay PC at 127.0.0.1, and the old head-marker cubes and lines hidden.
    [MenuItem("GCT600/Wall/Set Up Booth Wall (Poses + QR)")]
    static void SetUpBoothWall()
    {
        var scene = EditorSceneManager.GetActiveScene();
        var view = Object.FindFirstObjectByType<WallVirtualWebcam>(FindObjectsInactive.Include);
        var guide = view != null ? view.guide : null;
        if (view == null || guide == null)
        {
            EditorUtility.DisplayDialog("Wall", "Run 'Add Virtual Webcam View' first (it needs the scene's PhotoBoothGuide).", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Booth wall");
        int group = Undo.GetCurrentGroup();
        var log = new System.Text.StringBuilder("[Wall] Booth wall:\n");

        // Heads: the headsets send head-A / head-B (HeadPoseSender); the old wall listened on quest-A-head.
        foreach (var (name, slot) in new[] { ("Person_A", "A"), ("Person_B", "B") })
        {
            var head = HeadOf(name);
            if (head == null) continue;
            Undo.RecordObject(head, "Head channel");
            head.channel = "head-" + slot;
            head.serverAddress = "127.0.0.1";
            log.AppendLine($"- {name}: head channel head-{slot} on 127.0.0.1");
        }
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        if (streamManager != null)
        {
            Undo.RecordObject(streamManager, "Wall addresses");
            if (streamManager.wall1 != null) streamManager.wall1.ipAddress = "127.0.0.1";
            if (streamManager.wall2 != null) streamManager.wall2.ipAddress = "127.0.0.1";
            log.AppendLine("- StreamManager walls on 127.0.0.1");
        }

        // The head-marker cubes and lines of the earlier wall (debug views): hidden.
        foreach (var go in Object.FindObjectsByType<GameObject>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            string n = go.name;
            if (!(n.StartsWith("FakeHead") || n.StartsWith("ReceivedHead") || n == "WebcamMarker" ||
                  n == "ForwardIndicator" || n.StartsWith("Line_"))) continue;
            foreach (var r in go.GetComponents<Renderer>())
            {
                Undo.RecordObject(r, "Hide marker");
                r.enabled = false;
            }
            var line = go.GetComponent<CameraToHeadLine>();
            if (line != null)
            {
                Undo.RecordObject(line, "Hide marker");
                line.enabled = false;
            }
            log.AppendLine($"- hidden {n}");
        }

        // Each participant's current pose: guide A (left) and a copy for slot B (right) instead of the A/B board.
        Undo.RecordObject(guide, "Guide A");
        guide.slot = "A";
        var guideB = view.guideB;
        if (guideB == null)
        {
            var copy = Object.Instantiate(guide.gameObject, guide.transform.parent);
            copy.name = guide.gameObject.name + "_B";
            copy.transform.position = guide.transform.position + Vector3.down * 20f; // filmed alone by its panel camera
            Undo.RegisterCreatedObjectUndo(copy, "Guide B");
            guideB = copy.GetComponent<PhotoBoothGuide>();
        }
        Undo.RecordObject(guideB, "Guide B");
        guideB.slot = "B";
        Undo.RecordObject(view, "Wall panels");
        view.guideB = guideB;
        view.panelsAtTop = true;
        view.panelWidth = 0.16f;
        view.panelMaxHeight = 0.35f;
        log.AppendLine($"- poses: {guide.name} (slot A, top left), {guideB.name} (slot B, top right), 16% of the width");

        Undo.CollapseUndoOperations(group);
        if (Object.FindFirstObjectByType<SouvenirQrDisplay>(FindObjectsInactive.Include) == null)
        {
            EditorApplication.ExecuteMenuItem("GCT600/Photo Booth/Add Souvenir (Avatar Renders + QR)");
            log.AppendLine("- souvenir QR codes added (GCT600/Photo Booth/Add Souvenir)");
        }
        EditorSceneManager.MarkSceneDirty(scene);
        log.Append("Save the scene, then Play.");
        Debug.Log(log.ToString());
    }

    // The wall's corners show each participant's instructor clip of their current move (PhotoBoothDemoVideo, the
    // clips photobooth.app serves at :5000/demo/<target>.mp4) instead of the pose panels; each clip sits in the top
    // corner on its participant's side of the picture. Needs 'Set Up Booth Wall' first (guides for slots A and B).
    [MenuItem("GCT600/Wall/Show Instructor Demos In Corners")]
    static void ShowInstructorDemos()
    {
        var scene = EditorSceneManager.GetActiveScene();
        var view = Object.FindFirstObjectByType<WallVirtualWebcam>(FindObjectsInactive.Include);
        if (view == null || view.guide == null || view.guideB == null)
        {
            EditorUtility.DisplayDialog("Wall", "Run 'Set Up Booth Wall (Poses + QR)' first (guides for slots A and B).", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Instructor demos");
        int group = Undo.GetCurrentGroup();
        var log = new System.Text.StringBuilder("[Wall] Instructor demos:\n");
        PhotoBoothDemoVideo Demo(string slot, PhotoBoothGuide guide, PhotoBoothDemoVideo existing)
        {
            if (existing == null)
            {
                var go = new GameObject($"Wall_Demo_{slot}");
                go.transform.SetParent(view.transform, false);
                Undo.RegisterCreatedObjectUndo(go, "Demo " + slot);
                existing = go.AddComponent<PhotoBoothDemoVideo>();
            }
            Undo.RecordObject(existing, "Demo " + slot);
            existing.guide = guide;
            existing.serverAddress = "127.0.0.1";
            existing.showScreen = false;
            existing.mirror = true;
            log.AppendLine($"- {existing.name}: slot {slot}'s current move (from {guide.name})");
            return existing;
        }
        Undo.RecordObject(view, "Instructor demos");
        view.demoA = Demo("A", view.guide, view.demoA);
        view.demoB = Demo("B", view.guideB, view.demoB);
        foreach (var choice in Object.FindObjectsByType<WallAvatarChoice>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            if (choice.slot == "A") view.avatarA = choice;
            else if (choice.slot == "B") view.avatarB = choice;
        }
        log.AppendLine($"- side by avatar: A {(view.avatarA != null ? view.avatarA.name : "none (left)")}, " +
                       $"B {(view.avatarB != null ? view.avatarB.name : "none (right)")}");
        log.AppendLine($"- clip height {view.demoHeight:P0} of the screen (WallVirtualWebcam.demoHeight); pose panels off");
        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        log.Append("Save the scene, then Play (photobooth.app must be running: it serves the clips).");
        Debug.Log(log.ToString());
    }

    static void LinkSlot(GameObject avatar, string slot, int port, MixamoRetargeter retargeter, HybridAvatarRoot follower,
                         StreamManager streamManager)
    {
        var link = avatar.GetComponent<WallSlotAvatar>();
        if (link == null) link = Undo.AddComponent<WallSlotAvatar>(avatar);
        else Undo.RecordObject(link, "Slot avatar");
        link.slot = slot;
        link.port = port;
        link.retargeter = retargeter;
        link.follower = follower;
        link.streamManager = streamManager;
    }

    static HeadPoseReceiver HeadOf(string name)
    {
        var go = GameObject.Find(name);
        return go != null ? go.GetComponent<HeadPoseReceiver>() : null;
    }
}
