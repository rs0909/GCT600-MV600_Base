using System;
using System.Reflection;
using UnityEditor;
using UnityEngine;

// GCT600 > Wall > Fullscreen Game View (Ctrl+Shift+F11, again to close): a Game view without tab, toolbar or
// window border, covering a whole monitor, for the wall display run from the Editor. The Editor's own Game view
// has only Maximize (which keeps the Editor's toolbars); this opens a second Game view as a borderless popup.
//  - Main monitor: the one Unity's main window is on. "On Monitor To The Right" puts it one main-monitor width to
//    the right (a wall screen extended to the right in Windows display settings).
//  - Enter Play mode first, then open it (entering Play mode reloads the scripts, which closes it). Stats / Gizmos
//    stay off. A script reload or GCT600 > Wall > Close Fullscreen Game View closes it too.
[InitializeOnLoad]
public static class FullscreenGameView
{
    static readonly Type GameViewType = Type.GetType("UnityEditor.GameView,UnityEditor");
    static readonly PropertyInfo ShowToolbar =
        GameViewType?.GetProperty("showToolbar", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
    static EditorWindow window;

    // A script reload (or opening the Editor) closes a fullscreen view left open, so the Editor can always be
    // brought back (also when the shortcut cannot reach it). Entering Play mode reloads too: open it after that.
    static FullscreenGameView() => EditorApplication.delayCall += () => CloseAll();

    [MenuItem("GCT600/Wall/Close Fullscreen Game View")]
    static void CloseMenu() => CloseAll();

    static bool CloseAll()
    {
        bool closed = false;
        if (GameViewType == null) return false;
        foreach (var w in Resources.FindObjectsOfTypeAll(GameViewType))
            if (w is EditorWindow ew && (ew.titleContent?.text == Title ||
                                         (ShowToolbar != null && ShowToolbar.GetValue(ew) is bool bar && !bar)))
            {
                ew.Close();
                closed = true;
            }
        window = null;
        return closed;
    }

    [MenuItem("GCT600/Wall/Fullscreen Game View %#F11")]
    static void ToggleMain() => Toggle(0);

    [MenuItem("GCT600/Wall/Fullscreen Game View On Monitor To The Right")]
    static void ToggleRight() => Toggle(1);

    const string Title = "GCT600 Fullscreen";

    static void Toggle(int monitorsToTheRight)
    {
        if (CloseAll()) return; // it was open: the shortcut closes it
        if (GameViewType == null)
        {
            Debug.LogError("[FullscreenGameView] UnityEditor.GameView not found in this Unity version.");
            return;
        }
        window = (EditorWindow)ScriptableObject.CreateInstance(GameViewType);
        window.titleContent = new GUIContent(Title);
        ShowToolbar?.SetValue(window, false);
        // Window positions are in points; the monitor size is in pixels (Windows display scaling).
        float scale = EditorGUIUtility.pixelsPerPoint;
        var size = new Vector2(Screen.currentResolution.width, Screen.currentResolution.height) / scale;
        window.ShowPopup();
        window.position = new Rect(new Vector2(size.x * monitorsToTheRight, 0f), size);
        window.Focus();
        Debug.Log($"[FullscreenGameView] {size.x:F0} x {size.y:F0} points" +
                  (monitorsToTheRight > 0 ? " on the monitor to the right" : "") + ". Ctrl+Shift+F11 closes it.");
    }
}
