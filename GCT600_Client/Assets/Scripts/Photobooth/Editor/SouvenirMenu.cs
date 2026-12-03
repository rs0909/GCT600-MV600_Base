using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Wall display scene: adds the souvenir pieces next to the scene's PhotoPoseReceiver.
//   SouvenirRenderer   renders the team's avatar (Student) for every result and uploads it to the booth PC
//   SouvenirQrDisplay  shows each participant's QR code over the wall display
public static class SouvenirMenu
{
    const string RootName = "Souvenir";
    const string AvatarPath = "Assets/Avatars/Student.fbx";

    [MenuItem("GCT600/Photo Booth/Add Souvenir (Avatar Renders + QR)")]
    static void Add()
    {
        var receiver = Object.FindFirstObjectByType<PhotoPoseReceiver>(FindObjectsInactive.Include);
        if (receiver == null)
        {
            EditorUtility.DisplayDialog("Souvenir", "No PhotoPoseReceiver in this scene (GCT600/Photo Booth/Create Display).", "OK");
            return;
        }
        var root = GameObject.Find(RootName);
        if (root == null)
        {
            root = new GameObject(RootName);
            Undo.RegisterCreatedObjectUndo(root, "Souvenir");
        }
        var renderer = root.GetComponent<SouvenirRenderer>();
        if (renderer == null) renderer = Undo.AddComponent<SouvenirRenderer>(root);
        else Undo.RecordObject(renderer, "Souvenir");
        renderer.receiver = receiver;
        var avatar = AssetDatabase.LoadAssetAtPath<GameObject>(AvatarPath);
        renderer.humanoidPrefab = avatar != null ? avatar : receiver.humanoidPrefab;
        if (root.GetComponent<SouvenirQrDisplay>() == null) Undo.AddComponent<SouvenirQrDisplay>(root);

        EditorSceneManager.MarkSceneDirty(root.scene);
        Selection.activeGameObject = root;
        Debug.Log($"[Souvenir] Renders {(renderer.humanoidPrefab != null ? renderer.humanoidPrefab.name : "(no avatar!)")} " +
                  $"for {receiver.name} and uploads to {renderer.serverAddress}:{renderer.serverPort}; QR codes from relay " +
                  "channel 'souvenir'. Save the scene.");
    }
}
