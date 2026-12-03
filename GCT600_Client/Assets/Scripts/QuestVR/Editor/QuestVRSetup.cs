using Oculus.Avatar2;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Turns the open scene (AvatarQuest) into the full-VR, first-person version:
// passthrough off, Dojang room, room aligned to the real wall from camera.json, and a webcam-driven Mixamo
// avatar whose eyes are the headset's. Safe to run again: existing pieces are reused, not duplicated.
// After it, run Tools > Dojang > Set Up Lighting And Bake and save the scene.
public static class QuestVRSetup
{
    const string DojangPrefabPath = "Assets/Dojang/DojangRoom.prefab";
    const string MixamoModelPath = "Assets/Avatars/Student.fbx";
    const string AvatarName = "MixamoAvatar_FirstPerson";
    const string WebcamSpotName = "WebcamOrigin";

    [MenuItem("Tools/Quest VR/Set Up First-Person VR")]
    static void SetUp()
    {
        var scene = EditorSceneManager.GetActiveScene();
        if (scene.name != "AvatarQuest" &&
            !EditorUtility.DisplayDialog("Quest VR", $"The open scene is '{scene.name}', not AvatarQuest. Continue?", "Continue", "Cancel"))
            return;

        var rig = Object.FindFirstObjectByType<OVRCameraRig>();
        var slot = Object.FindFirstObjectByType<TaekwonQuestSlot>();
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        if (rig == null || slot == null || streamManager == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "Needs OVRCameraRig, TaekwonQuestSlot and StreamManager in the scene.", "OK");
            return;
        }
        if (slot.referenceSpace == null || slot.referenceSpace.IsChildOf(rig.transform))
        {
            EditorUtility.DisplayDialog("Quest VR", "TaekwonQuestSlot.referenceSpace must be set and outside the camera rig.", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Quest VR first-person setup");
        int group = Undo.GetCurrentGroup();
        var log = new System.Text.StringBuilder("[QuestVR] Setup:\n");

        // 1. Full VR: passthrough off.
        foreach (var manager in Object.FindObjectsByType<OVRManager>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            Undo.RecordObject(manager, "Passthrough off");
            manager.isInsightPassthroughEnabled = false;
        }
        foreach (var layer in Object.FindObjectsByType<OVRPassthroughLayer>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            Undo.RecordObject(layer.gameObject, "Passthrough off");
            layer.gameObject.SetActive(false);
            log.AppendLine($"- passthrough off ({layer.gameObject.name} disabled)");
        }
        Transform centerEye = rig.transform.Find("TrackingSpace/CenterEyeAnchor");
        var eyeCamera = centerEye != null ? centerEye.GetComponent<Camera>() : null;
        if (eyeCamera != null)
        {
            Undo.RecordObject(eyeCamera, "Opaque background");
            eyeCamera.clearFlags = CameraClearFlags.SolidColor;
            eyeCamera.backgroundColor = Color.black; // Alpha 1: nothing shows through any more.
        }

        // 2. Dojang room at the origin (built around Wall1).
        if (GameObject.Find("DojangRoom") == null)
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(DojangPrefabPath);
            if (prefab == null) { Debug.LogError($"[QuestVR] Missing {DojangPrefabPath}"); return; }
            var room = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
            room.transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            Undo.RegisterCreatedObjectUndo(room, "Dojang room");
            log.AppendLine("- DojangRoom added at (0,0,0)");
        }

        // 3. Webcam spot, same pose as AvatarWallDisplay's WebcamOrigin.
        var spotGo = GameObject.Find(WebcamSpotName);
        if (spotGo == null)
        {
            spotGo = new GameObject(WebcamSpotName);
            spotGo.transform.SetPositionAndRotation(new Vector3(0f, 0f, -0.1f), Quaternion.Euler(0f, 180f, 0f));
            Undo.RegisterCreatedObjectUndo(spotGo, "Webcam spot");
            log.AppendLine("- WebcamOrigin added at (0,0,-0.1) facing -Z");
        }

        // 4. Room alignment on the rig.
        var align = rig.GetComponent<QuestRoomAlignment>();
        if (align == null) align = Undo.AddComponent<QuestRoomAlignment>(rig.gameObject);
        Undo.RecordObject(align, "Room alignment");
        align.rig = rig.transform;
        align.referenceSpace = slot.referenceSpace;
        align.webcamSpot = spotGo.transform;
        log.AppendLine("- " + CopyCalibration(align));

        // 5. Pose stream from the PC.
        var stream = streamManager.GetComponent<QuestPoseStream>();
        if (stream == null) stream = Undo.AddComponent<QuestPoseStream>(streamManager.gameObject);
        Undo.RecordObject(stream, "Pose stream");
        stream.streamManager = streamManager;
        stream.addressFrom = slot.headSender;
        log.AppendLine($"- QuestPoseStream on {streamManager.name} (port {stream.posePort})");

        // 6. The body the headset looks out of: the team's QuestBodyIK characters when the scene has them
        //    (Set Up Avatar Choice), otherwise the webcam-driven Mixamo avatar.
        if (Object.FindFirstObjectByType<QuestBodyIK>(FindObjectsInactive.Include) != null)
        {
            log.AppendLine("- first-person body: QuestBodyIK character(s) in the scene, no Mixamo avatar added");
            Undo.CollapseUndoOperations(group);
            EditorSceneManager.MarkSceneDirty(scene);
            log.Append("Next: Tools > Dojang > Set Up Lighting And Bake, then save the scene.");
            Debug.Log(log.ToString());
            return;
        }
        var avatarGo = GameObject.Find(AvatarName);
        var firstPerson = avatarGo != null ? avatarGo.GetComponent<MixamoFirstPerson>() : null;
        GameObject avatar = avatarGo;
        if (avatar == null)
        {
            var model = AssetDatabase.LoadAssetAtPath<GameObject>(MixamoModelPath);
            if (model == null) { Debug.LogError($"[QuestVR] Missing {MixamoModelPath}"); return; }
            avatar = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
            avatar.name = AvatarName;
            avatar.transform.SetPositionAndRotation(new Vector3(0f, 0f, -2f), Quaternion.identity);
            Undo.RegisterCreatedObjectUndo(avatar, "Mixamo avatar");
            log.AppendLine($"- {AvatarName} added (Student.fbx)");
        }
        var retargeter = avatar.GetComponent<MixamoRetargeter>();
        if (retargeter == null) retargeter = Undo.AddComponent<MixamoRetargeter>(avatar);
        Undo.RecordObject(retargeter, "Retargeter");
        retargeter.streamManager = streamManager;
        retargeter.applyRootPosition = false; // MixamoFirstPerson places the avatar on the headset.
        if (firstPerson == null) firstPerson = Undo.AddComponent<MixamoFirstPerson>(avatar);
        Undo.RecordObject(firstPerson, "First person");
        firstPerson.retargeter = retargeter;
        firstPerson.centerEye = centerEye;
        firstPerson.localMetaAvatar = slot.avatarSender != null ? slot.avatarSender.GetComponent<OvrAvatarEntity>() : null;
        log.AppendLine($"- MixamoFirstPerson: eyes on {(centerEye != null ? centerEye.name : "(auto)")}, " +
                       $"Meta avatar hidden: {(firstPerson.localMetaAvatar != null ? firstPerson.localMetaAvatar.name : "none found")}");

        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        log.Append("Next: Tools > Dojang > Set Up Lighting And Bake, then save the scene.");
        Debug.Log(log.ToString());
    }

    // Room (Dojang): side walls at x = +-3.5, front wall z = 0, back wall z = -5, about 2.9 m high; the webcam
    // wall (Wall1) covers x -2..2 at z = 0. The guide goes left of it, turned towards the middle; the result
    // board hangs flat on the right side wall, facing into the room (yaw 90: its readable -z side looks to -x).
    const string BoothRootName = "QuestBoothPanels";
    static readonly Vector3 GuideCentre = new Vector3(-2.65f, 0.5f, -0.4f);
    const float GuideYaw = -30f;
    const float GuideScale = 0.45f;
    static readonly Vector3 BoardCentre = new Vector3(3.42f, 0.1f, -2.0f);
    const float BoardYaw = 90f;

    [MenuItem("Tools/Quest VR/Add Booth Guide And Result Board")]
    static void AddBoothPanels()
    {
        var scene = EditorSceneManager.GetActiveScene();
        if (scene.name != "AvatarQuest" &&
            !EditorUtility.DisplayDialog("Quest VR", $"The open scene is '{scene.name}', not AvatarQuest. Continue?", "Continue", "Cancel"))
            return;
        var existing = GameObject.Find(BoothRootName);
        if (existing != null)
        {
            // Already built: only move the result board to its current place.
            var existingBoard = existing.GetComponentInChildren<PhotoChoiceBoard>(true);
            if (existingBoard == null || existingBoard.boardAnchor == null)
            {
                EditorUtility.DisplayDialog("Quest VR", $"'{BoothRootName}' has no board anchor. Delete it and run again.", "OK");
                return;
            }
            Undo.RecordObject(existingBoard.boardAnchor, "Move result board");
            existingBoard.boardAnchor.SetPositionAndRotation(BoardCentre, Quaternion.Euler(0f, BoardYaw, 0f));
            EditorSceneManager.MarkSceneDirty(scene);
            Selection.activeGameObject = existingBoard.boardAnchor.gameObject;
            Debug.Log($"[QuestVR] Result board moved to {BoardCentre}, yaw {BoardYaw} (right side wall). Save the scene and build.");
            return;
        }
        var slot = Object.FindFirstObjectByType<TaekwonQuestSlot>();
        var align = Object.FindFirstObjectByType<QuestRoomAlignment>();
        if (align == null)
            Debug.LogWarning("[QuestVR] No QuestRoomAlignment; run Set Up First-Person VR first so the results face you.");

        Undo.SetCurrentGroupName("Quest booth panels");
        int group = Undo.GetCurrentGroup();

        var root = new GameObject(BoothRootName);
        var link = root.AddComponent<QuestBoothPanels>();
        var panels = new GameObject("Panels (activated at runtime)");
        panels.transform.SetParent(root.transform, false);

        // Pose guide: target pose + live people, scaled down to fit beside the wall.
        var guideGo = new GameObject("PhotoBoothGuide");
        guideGo.transform.SetParent(panels.transform, false);
        guideGo.transform.SetPositionAndRotation(GuideCentre, Quaternion.Euler(0f, GuideYaw, 0f));
        guideGo.transform.localScale = Vector3.one * GuideScale;
        var guide = guideGo.AddComponent<PhotoBoothGuide>();
        // Content spans x -0.4..2.2 (target at 0, two people from 1.0, 0.8 apart): centre it on the object.
        var target = new GameObject("Target").transform;
        target.SetParent(guideGo.transform, false);
        target.localPosition = new Vector3(-0.9f, 0f, 0f);
        guide.targetAnchor = target;
        var people = new GameObject("People").transform;
        people.SetParent(guideGo.transform, false);
        people.localPosition = new Vector3(0.1f, 0f, 0f);
        guide.peopleAnchor = people;
        guide.lineWidth = 0.035f * GuideScale; // LineRenderer width is in world units

        // Result board: four shots, A (MediaPipe) and B (EgoExoMoCap) side by side.
        var resultsGo = new GameObject("PhotoBoothResults");
        resultsGo.transform.SetParent(panels.transform, false);
        var receiver = resultsGo.AddComponent<PhotoPoseReceiver>();
        var spot = GameObject.Find(WebcamSpotName);
        if (spot != null) receiver.displayOrigin = spot.transform;
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(MixamoModelPath);
        if (model != null) receiver.humanoidPrefab = model;
        var anchor = new GameObject("BoardAnchor").transform;
        anchor.SetParent(resultsGo.transform, false);
        anchor.SetPositionAndRotation(BoardCentre, Quaternion.Euler(0f, BoardYaw, 0f));
        var board = resultsGo.AddComponent<PhotoChoiceBoard>();
        board.receiver = receiver;
        board.boardAnchor = anchor;
        board.rows = 4;
        board.figureScale = 0.3f;
        board.columnSpacing = 0.6f;
        board.rowSpacing = 0.62f;
        board.characterSize = 0.018f;
        board.labelA = "A"; // the headset has no Hangul font for TextMesh
        board.labelB = "B";

        panels.SetActive(false);
        link.panels = panels;
        link.guide = guide;
        link.receiver = receiver;
        link.board = board;
        link.addressFrom = slot != null ? slot.headSender : null;
        link.alignment = align;
        link.keepUnlitShader = Shader.Find("Universal Render Pipeline/Unlit");

        Undo.RegisterCreatedObjectUndo(root, "Quest booth panels");
        LinkChoice(root.AddComponent<QuestChoiceController>(), root, slot);
        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        Selection.activeGameObject = root;
        Debug.Log($"[QuestVR] Added {BoothRootName}: guide at {GuideCentre} (left of the wall), result board at {BoardCentre} " +
                  $"(right), relay address from {(link.addressFrom != null ? link.addressFrom.name : "the panels' own fields")}. " +
                  "Save the scene and build.");
    }

    // The webcam video on the VR wall, mirrored like the digital wall's virtual webcam view.
    [MenuItem("Tools/Quest VR/Mirror Webcam Video On Wall")]
    static void MirrorWallVideo()
    {
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        Transform quad = streamManager != null && streamManager.wall1 != null ? streamManager.wall1.quadTransform : null;
        if (quad == null || quad.GetComponent<Renderer>() == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "No wall1 quad with a Renderer on the StreamManager.", "OK");
            return;
        }
        if (quad.GetComponent<MirrorTexture>() == null) Undo.AddComponent<MirrorTexture>(quad.gameObject);
        EditorSceneManager.MarkSceneDirty(quad.gameObject.scene);
        Selection.activeGameObject = quad.gameObject;
        Debug.Log($"[QuestVR] {quad.name}: webcam video mirrored. Save the scene and build.");
    }

    // The webcam video on the VR wall as the camera sees it: the booth's preview has text drawn on it (target,
    // scores), which a mirrored picture shows backwards.
    [MenuItem("Tools/Quest VR/Show Webcam Video Unmirrored On Wall")]
    static void UnmirrorWallVideo()
    {
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        Transform quad = streamManager != null && streamManager.wall1 != null ? streamManager.wall1.quadTransform : null;
        var mirror = quad != null ? quad.GetComponent<MirrorTexture>() : null;
        if (mirror == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "The wall1 quad has no MirrorTexture: the video is already unmirrored.", "OK");
            return;
        }
        Undo.RecordObject(mirror, "Unmirror wall video");
        mirror.mirror = false;
        EditorSceneManager.MarkSceneDirty(quad.gameObject.scene);
        Selection.activeGameObject = quad.gameObject;
        Debug.Log($"[QuestVR] {quad.name}: webcam video shown unmirrored (text reads normally). Save the scene and build.");
    }

    // The other participant as a second Student avatar (QuestOtherAvatar), and the headset's own body switched to
    // its own slot's pose port. Needs the booth's "pose_slot_ports" (A 5056, B 5057) and adb reverse of both.
    const string OtherAvatarName = "OtherParticipantAvatar";

    [MenuItem("Tools/Quest VR/Add Other Participant Avatar")]
    static void AddOtherParticipant()
    {
        var scene = EditorSceneManager.GetActiveScene();
        var slot = Object.FindFirstObjectByType<TaekwonQuestSlot>();
        var streamManager = Object.FindFirstObjectByType<StreamManager>();
        var stream = streamManager != null ? streamManager.GetComponent<QuestPoseStream>() : null;
        if (slot == null || streamManager == null || stream == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "Run 'Set Up First-Person VR' first (needs TaekwonQuestSlot, " +
                                        "StreamManager and QuestPoseStream).", "OK");
            return;
        }
        if (GameObject.Find(OtherAvatarName) != null)
        {
            EditorUtility.DisplayDialog("Quest VR", $"'{OtherAvatarName}' already exists. Delete it to rebuild.", "OK");
            return;
        }
        var model = AssetDatabase.LoadAssetAtPath<GameObject>(MixamoModelPath);
        if (model == null) { Debug.LogError($"[QuestVR] Missing {MixamoModelPath}"); return; }

        Undo.SetCurrentGroupName("Other participant avatar");
        int group = Undo.GetCurrentGroup();

        // Own body: this headset's wearer, not whoever stands left-most.
        Undo.RecordObject(stream, "Own slot port");
        stream.useSlotPort = true;
        stream.questSlot = slot;

        var avatar = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
        avatar.name = OtherAvatarName;
        avatar.transform.SetPositionAndRotation(new Vector3(1f, 0f, -2f), Quaternion.identity);
        Undo.RegisterCreatedObjectUndo(avatar, "Other avatar");
        var retargeter = avatar.AddComponent<MixamoRetargeter>();
        var own = Object.FindObjectsByType<MixamoRetargeter>(FindObjectsInactive.Include, FindObjectsSortMode.None)
            .FirstOrDefault(r => r != retargeter);
        if (own != null) // the same bone mapping as the headset's own body
        {
            retargeter.mirrorX = own.mirrorX;
            retargeter.smoothing = own.smoothing;
        }
        retargeter.streamManager = null; // QuestOtherAvatar hands it the other slot's client
        retargeter.applyRootPosition = false;

        var proxy = new GameObject("OtherHeadProxy");
        Undo.RegisterCreatedObjectUndo(proxy, "Other head proxy");
        var follower = avatar.AddComponent<MixamoFirstPerson>();
        follower.retargeter = retargeter;
        follower.centerEye = proxy.transform;
        follower.hideHead = false; // seen from outside
        follower.hideLocalMetaAvatar = false;
        follower.localMetaAvatar = null;

        var controller = new GameObject("OtherParticipant");
        Undo.RegisterCreatedObjectUndo(controller, "Other participant");
        var other = controller.AddComponent<QuestOtherAvatar>();
        other.questSlot = slot;
        other.streamManager = streamManager;
        other.retargeter = retargeter;
        other.follower = follower;
        other.headProxy = proxy.transform;

        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        Selection.activeGameObject = controller;
        Debug.Log("[QuestVR] Other participant: Student driven by the other slot's pose port, placed at the other " +
                  "headset's head; own body now reads its own slot's port. Booth: \"pose_slot_ports\": " +
                  "{\"A\": 5056, \"B\": 5057}; adb reverse tcp:5056 tcp:5056 and tcp:5057 tcp:5057. Save and build.");
    }

    // Avatar choice: each participant picks the taekwondo boy or girl when the app starts (QuestAvatarChoice).
    // Own body: the team's TaekwondoBoy (QuestBodyIK + WebcamLegs) and a TaekwondoGirl with the same drivers.
    // Other participant: a retargeted copy of each (QuestOtherAvatar.candidates); the one the other headset
    // picked is shown. Replaces the Student avatars (MixamoAvatar_FirstPerson, OtherParticipantAvatar), turns
    // off the standing girl on the mat (kept for later), and points the webcam legs at the headset's own
    // pose port (5056 / 5057) instead of server_pose's single-client 5050.
    const string BoyModelPath = "Assets/Avatars/TaekwondoBoy/final_taekwondo_boy.fbx";
    const string GirlModelPath = "Assets/Avatars/TaekwondoGirl/final_taekwondo_girl.fbx";
    const string ChoiceName = "AvatarChoice";

    [MenuItem("Tools/Quest VR/Set Up Avatar Choice (Boy - Girl)")]
    static void SetUpAvatarChoice()
    {
        var scene = EditorSceneManager.GetActiveScene();
        if (scene.name != "AvatarQuest" &&
            !EditorUtility.DisplayDialog("Quest VR", $"The open scene is '{scene.name}', not AvatarQuest. Continue?", "Continue", "Cancel"))
            return;
        if (GameObject.Find(ChoiceName) != null)
        {
            EditorUtility.DisplayDialog("Quest VR", $"'{ChoiceName}' already exists. Delete it (and the Other_* and " +
                                        "*_Player avatars) to rebuild.", "OK");
            return;
        }
        var rig = Object.FindFirstObjectByType<OVRCameraRig>();
        var slot = Object.FindFirstObjectByType<TaekwonQuestSlot>();
        var other = Object.FindFirstObjectByType<QuestOtherAvatar>(FindObjectsInactive.Include);
        var bodies = Object.FindObjectsByType<QuestBodyIK>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        var boyIK = bodies.FirstOrDefault(b => b.name == "TaekwondoBoy") ?? bodies.FirstOrDefault();
        var boyModel = AssetDatabase.LoadAssetAtPath<GameObject>(BoyModelPath);
        var girlModel = AssetDatabase.LoadAssetAtPath<GameObject>(GirlModelPath);
        if (rig == null || slot == null || other == null || other.headProxy == null || boyIK == null ||
            boyModel == null || girlModel == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "Needs OVRCameraRig, TaekwonQuestSlot, QuestOtherAvatar with a head " +
                                        "proxy (Add Other Participant Avatar), the TaekwondoBoy with QuestBodyIK, and " +
                                        $"{BoyModelPath} / {GirlModelPath}.", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Avatar choice");
        int group = Undo.GetCurrentGroup();
        var log = new System.Text.StringBuilder("[QuestVR] Avatar choice:\n");

        // Own body: the girl as the player, driven like the boy.
        var decoGirl = GameObject.Find("TaekwondoGirl"); // the team's standing girl on the mat
        var ownGirl = (GameObject)PrefabUtility.InstantiatePrefab(girlModel, scene);
        ownGirl.name = "TaekwondoGirl_Player";
        ownGirl.transform.SetPositionAndRotation(boyIK.transform.position, boyIK.transform.rotation);
        Undo.RegisterCreatedObjectUndo(ownGirl, "Player girl");
        var boyAnim = boyIK.GetComponent<Animator>();
        var girlAnim = ownGirl.GetComponent<Animator>();
        Undo.RecordObject(girlAnim, "Girl animator");
        girlAnim.runtimeAnimatorController = boyAnim.runtimeAnimatorController;
        girlAnim.applyRootMotion = boyAnim.applyRootMotion;
        girlAnim.cullingMode = boyAnim.cullingMode;
        var girlIK = Undo.AddComponent<QuestBodyIK>(ownGirl);
        EditorUtility.CopySerialized(boyIK, girlIK);
        girlIK.hideInFirstPerson = MatchRenderers(boyIK.hideInFirstPerson, ownGirl);
        if (boyIK.webcamLegs != null)
        {
            var girlLegs = Undo.AddComponent<WebcamLegs>(ownGirl);
            EditorUtility.CopySerialized(boyIK.webcamLegs, girlLegs);
            girlIK.webcamLegs = girlLegs;
        }
        log.AppendLine($"- {ownGirl.name}: QuestBodyIK/WebcamLegs copied from {boyIK.name}; hidden in first person: " +
                       string.Join(", ", girlIK.hideInFirstPerson.Where(r => r != null).Select(r => r.name)));
        foreach (var body in new[] { boyIK.gameObject, ownGirl })
        {
            Undo.RecordObject(body, "Own body off until picked");
            body.SetActive(false); // QuestAvatarChoice turns the picked one on
        }
        if (decoGirl != null)
        {
            Undo.RecordObject(decoGirl, "Standing girl off");
            decoGirl.SetActive(false);
            log.AppendLine("- the standing TaekwondoGirl on the mat is turned off (kept in the scene)");
        }

        // Other participant: one retargeted copy per character.
        var oldFollower = other.follower;
        var oldRetargeter = other.retargeter;
        MixamoFirstPerson MakeOther(GameObject model, string name)
        {
            var go = (GameObject)PrefabUtility.InstantiatePrefab(model, scene);
            go.name = name;
            go.transform.SetPositionAndRotation(new Vector3(1f, 0f, -2f), Quaternion.identity);
            Undo.RegisterCreatedObjectUndo(go, name);
            var r = Undo.AddComponent<MixamoRetargeter>(go);
            if (oldRetargeter != null)
            {
                r.mirrorX = oldRetargeter.mirrorX;
                r.smoothing = oldRetargeter.smoothing;
            }
            r.streamManager = null; // QuestOtherAvatar hands it the other slot's client
            r.applyRootPosition = false;
            var f = Undo.AddComponent<MixamoFirstPerson>(go);
            f.retargeter = r;
            f.centerEye = other.headProxy;
            f.hideHead = false; // seen from outside
            f.hideLocalMetaAvatar = false;
            f.localMetaAvatar = null;
            return f;
        }
        var otherBoy = MakeOther(boyModel, "Other_TaekwondoBoy");
        var otherGirl = MakeOther(girlModel, "Other_TaekwondoGirl");
        otherGirl.gameObject.SetActive(false);
        Undo.RecordObject(other, "Other candidates");
        other.candidates = new[] { otherBoy, otherGirl };
        other.follower = otherBoy;
        other.retargeter = otherBoy.retargeter;
        log.AppendLine("- other participant: Other_TaekwondoBoy / Other_TaekwondoGirl (the other headset's pick)");

        // The Student avatars are replaced.
        if (oldFollower != null && oldFollower != otherBoy && oldFollower != otherGirl)
        {
            log.AppendLine($"- removed {oldFollower.name} (Student, other participant)");
            Undo.DestroyObjectImmediate(oldFollower.gameObject);
        }
        var mixamoOwn = GameObject.Find(AvatarName);
        if (mixamoOwn != null)
        {
            log.AppendLine($"- removed {AvatarName} (Student, own body)");
            Undo.DestroyObjectImmediate(mixamoOwn);
        }

        // Webcam legs from this headset's own pose port.
        foreach (var receiver in Object.FindObjectsByType<WebcamPoseReceiver>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            Undo.RecordObject(receiver, "Own slot port");
            receiver.questSlot = slot;
            log.AppendLine($"- {receiver.name}: webcam legs from the own slot port ({receiver.slotPortA} / {receiver.slotPortB})");
        }

        // The picker.
        var root = new GameObject(ChoiceName);
        Undo.RegisterCreatedObjectUndo(root, "Avatar choice");
        var choice = root.AddComponent<QuestAvatarChoice>();
        choice.options = new[]
        {
            new QuestAvatarChoice.Option { id = "boy", label = "Boy", ownBody = boyIK.gameObject, otherIndex = 0 },
            new QuestAvatarChoice.Option { id = "girl", label = "Girl", ownBody = ownGirl, otherIndex = 1 },
        };
        choice.questSlot = slot;
        choice.otherAvatar = other;
        choice.centerEye = rig.transform.Find("TrackingSpace/CenterEyeAnchor");
        choice.lineShader = Shader.Find("Universal Render Pipeline/Unlit");

        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(scene);
        Selection.activeGameObject = root;
        log.Append("Save the scene and build. Relay channels avatar-A / avatar-B; adb reverse 5056 and 5057 on both headsets.");
        Debug.Log(log.ToString());
    }

    // The girl's renderers with the same names as the boy's (else the ones named like a head).
    static Renderer[] MatchRenderers(Renderer[] boyRenderers, GameObject girl)
    {
        var girls = girl.GetComponentsInChildren<Renderer>(true);
        var found = (boyRenderers ?? new Renderer[0]).Where(r => r != null)
            .Select(r => girls.FirstOrDefault(g => g.name == r.name)).Where(g => g != null).ToList();
        if (found.Count == 0)
            found = girls.Where(g => g.name.ToLowerInvariant().Contains("head")).ToList();
        return found.Distinct().ToArray();
    }

    // The instructor's demonstration clip of the current target, looped above the booth guide (PhotoBoothDemoVideo).
    // Clips: python -m photobooth.mocap_template make/clip (templates/<target>.mp4), served by photobooth.app on 5000.
    const float DemoVideoAboveGuide = 1.5f; // metres above the guide's origin to the clip's centre
    const float DemoVideoHeight = 0.8f;

    [MenuItem("Tools/Quest VR/Add Demo Video Above Booth Guide")]
    static void AddDemoVideo()
    {
        var root = GameObject.Find(BoothRootName);
        var link = root != null ? root.GetComponent<QuestBoothPanels>() : null;
        if (link == null || link.guide == null || link.panels == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "Run 'Add Booth Guide And Result Board' first.", "OK");
            return;
        }
        if (link.demoVideo != null)
        {
            Selection.activeGameObject = link.demoVideo.gameObject;
            EditorUtility.DisplayDialog("Quest VR", $"'{link.demoVideo.name}' already exists (selected). Move it there " +
                                        "or delete it to rebuild.", "OK");
            return;
        }
        Undo.SetCurrentGroupName("Booth demo video");
        int group = Undo.GetCurrentGroup();
        var go = new GameObject("DemoVideo");
        Undo.RegisterCreatedObjectUndo(go, "Demo video");
        go.transform.SetParent(link.panels.transform, false);
        Transform guide = link.guide.transform;
        go.transform.SetPositionAndRotation(guide.position + Vector3.up * DemoVideoAboveGuide, guide.rotation);
        var video = go.AddComponent<PhotoBoothDemoVideo>();
        video.guide = link.guide;
        video.height = DemoVideoHeight;
        video.shader = Shader.Find("Universal Render Pipeline/Unlit");
        Undo.RecordObject(link, "Link demo video");
        link.demoVideo = video;
        Undo.CollapseUndoOperations(group);
        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = go;
        Debug.Log($"[QuestVR] Demo video {DemoVideoAboveGuide} m above the booth guide ({go.transform.position}); it loops " +
                  "http://<relay PC>:5000/demo/<target>.mp4 while that target is being shot. Move it if it hides " +
                  "something, then save the scene and build.");
    }

    // A/B picks with the controller on the result board (QuestChoiceController), for a scene that already has
    // the booth panels.
    [MenuItem("Tools/Quest VR/Add Controller A-B Choice")]
    static void AddChoiceMenu()
    {
        var root = GameObject.Find(BoothRootName);
        if (root == null)
        {
            EditorUtility.DisplayDialog("Quest VR", "Run 'Add Booth Guide And Result Board' first.", "OK");
            return;
        }
        var choice = root.GetComponent<QuestChoiceController>();
        if (choice == null) choice = Undo.AddComponent<QuestChoiceController>(root);
        else Undo.RecordObject(choice, "Link A-B choice");
        LinkChoice(choice, root, Object.FindFirstObjectByType<TaekwonQuestSlot>());
        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = root;
        Debug.Log($"[QuestVR] A-B choice on {BoothRootName} (slot from {(choice.questSlot != null ? "slot.txt" : "slotOverride")}, " +
                  "relay channel choice-<slot>). Save the scene and build.");
    }

    static void LinkChoice(QuestChoiceController choice, GameObject root, TaekwonQuestSlot slot)
    {
        choice.board = root.GetComponentInChildren<PhotoChoiceBoard>(true);
        choice.receiver = choice.board != null ? choice.board.receiver : null;
        choice.questSlot = slot;
        choice.addressFrom = slot != null ? slot.headSender : null;
        choice.lineShader = Shader.Find("Universal Render Pipeline/Unlit");
    }

    [MenuItem("Tools/Quest VR/Copy Webcam Calibration")]
    static void CopyCalibrationMenu()
    {
        var align = Object.FindFirstObjectByType<QuestRoomAlignment>(FindObjectsInactive.Include);
        if (align == null)
        {
            EditorUtility.DisplayDialog("Quest VR", $"No QuestRoomAlignment in the open scene " +
                                        $"'{EditorSceneManager.GetActiveScene().name}'. Open AvatarQuest " +
                                        "(or run Set Up First-Person VR there first).", "OK");
            return;
        }
        Undo.RecordObject(align, "Copy webcam calibration");
        Debug.Log("[QuestVR] " + CopyCalibration(align));
        EditorSceneManager.MarkSceneDirty(align.gameObject.scene);
    }

    static string CopyCalibration(QuestRoomAlignment align)
    {
        if (!BoothCameraFile.TryLoad(BoothCameraFile.DefaultPath, out var cam, out string error))
        {
            align.calibrated = false;
            Debug.LogWarning("[QuestVR] " + error);
            return "webcam calibration NOT copied: " + error;
        }
        align.calibrated = true;
        align.webcamPosition = cam.position;
        align.webcamRotation = cam.rotation;
        align.calibrationSource = $"camera.json, rms {cam.rmsPx:F1} px, copied {System.DateTime.Now:yyyy-MM-dd HH:mm}";
        // Each other Quest's own pose (calibrate_pose --slot B), so it places its rig in its own tracking space.
        var poses = new System.Collections.Generic.List<QuestRoomAlignment.SlotPose>();
        foreach (string slot in new[] { "B" })
            if (BoothCameraFile.TryLoadSlot(BoothCameraFile.DefaultPath, slot, out var own, out string when))
                poses.Add(new QuestRoomAlignment.SlotPose
                {
                    slot = slot, webcamPosition = own.position, webcamRotation = own.rotation,
                    source = $"camera.json slots.{slot}, rms {own.rmsPx:F1} px, calibrated {when}",
                });
        align.slotPoses = poses.ToArray();
        if (align.questSlot == null) align.questSlot = Object.FindFirstObjectByType<TaekwonQuestSlot>();
        string slots = poses.Count > 0 ? $"; own poses for {string.Join(", ", poses.Select(p => p.slot))}"
                                       : "; no other slot calibrated (calibrate_pose --slot B)";
        return $"webcam calibration copied ({align.calibrationSource}{slots})";
    }
}
