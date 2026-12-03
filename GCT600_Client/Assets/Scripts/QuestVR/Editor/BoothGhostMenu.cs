using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// Tools > Quest VR > Add Instructor Ghost Linked To Booth: the collaborator's instructor ghost (Tools > Poomsae >
// Add Instructor Ghost To Scene: ghost body, Poomsae/Ghost material, pose card on Wall1) plus BoothGhostLink, so
// the ghost shows this headset participant's current booth target instead of stepping through the poses by itself.
// Safe to run again: an existing ghost is reused and only linked.
public static class BoothGhostMenu
{
    [MenuItem("Tools/Quest VR/Add Instructor Ghost Linked To Booth")]
    static void Add()
    {
        var ghost = Object.FindFirstObjectByType<InstructorGhost>(FindObjectsInactive.Include);
        if (ghost == null)
        {
            EditorApplication.ExecuteMenuItem("Tools/Poomsae/Add Instructor Ghost To Scene");
            ghost = Object.FindFirstObjectByType<InstructorGhost>(FindObjectsInactive.Include);
            if (ghost == null) return; // the Poomsae menu said why
        }
        var link = ghost.GetComponent<BoothGhostLink>();
        if (link == null) link = Undo.AddComponent<BoothGhostLink>(ghost.gameObject);
        Undo.RecordObject(link, "Link instructor ghost");
        link.ghost = ghost;
        link.card = Object.FindFirstObjectByType<PoseCardDisplay>(FindObjectsInactive.Include);
        var panels = Object.FindFirstObjectByType<QuestBoothPanels>(FindObjectsInactive.Include);
        link.guide = panels != null ? panels.guide : null;
        foreach (var stepper in Object.FindObjectsByType<PoomsaeGuide>(FindObjectsInactive.Include, FindObjectsSortMode.None))
        {
            Undo.RecordObject(stepper, "Booth drives the ghost");
            stepper.enabled = false;
        }
        EditorSceneManager.MarkSceneDirty(ghost.gameObject.scene);
        Selection.activeGameObject = ghost.gameObject;
        if (link.guide == null)
            Debug.LogWarning("[QuestVR] No QuestBoothPanels guide (Tools > Quest VR > Add Booth Guide And Result Board); " +
                             "set BoothGhostLink.guide by hand.");
        Debug.Log($"[QuestVR] InstructorGhost linked to the booth (targets {string.Join(", ", link.targets)}). " +
                  "Save the scene and build both Quests.");
    }
}
