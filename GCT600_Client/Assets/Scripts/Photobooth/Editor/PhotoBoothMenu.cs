using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

// Adds a PhotoBoothDisplay (PhotoPoseReceiver + four strip anchors) or a PhotoBoothGuide (live target pose
// and scores) to the active scene.
public static class PhotoBoothMenu
{
    const string RootName = "PhotoBoothDisplay";
    const string HumanoidModelPath = "Assets/Avatars/Student.fbx";
    const int Slots = 4;
    const float SlotSpacing = 1.2f;
    const float RowDistance = 2.5f;

    const string GuideName = "PhotoBoothGuide";
    // Left of the wall-display avatars, facing the scene camera (which looks along +Z).
    static readonly Vector3 GuidePosition = new Vector3(-2.4f, 0f, -2.6f);

    [MenuItem("GCT600/Photo Booth/Create Guide")]
    static void CreateGuide()
    {
        Scene scene = SceneManager.GetActiveScene();
        foreach (GameObject go in scene.GetRootGameObjects())
        {
            if (go.name == GuideName)
            {
                Debug.LogWarning($"[PhotoBooth] '{GuideName}' already exists in scene '{scene.name}'. Nothing was created.", go);
                Selection.activeGameObject = go;
                return;
            }
        }

        GameObject root = new GameObject(GuideName);
        root.transform.position = GuidePosition;
        PhotoBoothGuide guide = root.AddComponent<PhotoBoothGuide>();

        Transform target = new GameObject("Target").transform;
        target.SetParent(root.transform, false);
        guide.targetAnchor = target;

        Transform people = new GameObject("People").transform;
        people.SetParent(root.transform, false);
        people.localPosition = new Vector3(1.0f, 0f, 0f);
        guide.peopleAnchor = people;

        Undo.RegisterCreatedObjectUndo(root, "Create Photo Booth Guide");
        Selection.activeGameObject = root;
        Debug.Log($"[PhotoBooth] Created '{GuideName}' in scene '{scene.name}' at {GuidePosition}.", root);
    }

    [MenuItem("GCT600/Photo Booth/Create Display")]
    static void Create()
    {
        Scene scene = SceneManager.GetActiveScene();
        foreach (GameObject go in scene.GetRootGameObjects())
        {
            if (go.name == RootName)
            {
                Debug.LogWarning($"[PhotoBooth] '{RootName}' already exists in scene '{scene.name}'. Nothing was created.", go);
                Selection.activeGameObject = go;
                return;
            }
        }

        Undo.SetCurrentGroupName("Create Photo Booth Display");
        int undoGroup = Undo.GetCurrentGroup();

        GameObject root = new GameObject(RootName);
        // A row of four spots in front of the scene origin, like the four frames of a photo strip.
        root.transform.position = new Vector3(0f, 0f, RowDistance);

        PhotoPoseReceiver receiver = root.AddComponent<PhotoPoseReceiver>();
        receiver.stripAnchors = new Transform[Slots];
        for (int i = 0; i < Slots; i++)
        {
            Transform anchor = new GameObject($"Frame_{i + 1}").transform;
            anchor.SetParent(root.transform, false);
            anchor.localPosition = new Vector3((i - (Slots - 1) * 0.5f) * SlotSpacing, 0f, 0f);
            receiver.stripAnchors[i] = anchor;
        }

        // Same mapping as the head lines when the occlusion rig exists.
        GameObject webcamOrigin = GameObject.Find("WebcamOrigin");
        if (webcamOrigin != null) receiver.displayOrigin = webcamOrigin.transform;

        GameObject model = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidModelPath);
        if (model != null) receiver.humanoidPrefab = model;
        else Debug.LogWarning($"[PhotoBooth] '{HumanoidModelPath}' not found; only stick figures will be shown.", root);

        Undo.RegisterCreatedObjectUndo(root, "Create Photo Booth Display");
        Undo.CollapseUndoOperations(undoGroup);
        Selection.activeGameObject = root;
        Debug.Log($"[PhotoBooth] Created '{RootName}' in scene '{scene.name}' " +
                  $"(Display Origin: {(webcamOrigin != null ? "WebcamOrigin" : "none")}).", root);
    }
}
