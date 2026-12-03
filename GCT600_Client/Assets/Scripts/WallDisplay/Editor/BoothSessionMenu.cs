using UnityEditor;
using UnityEngine;

// GCT600 > Wall > New Booth Session (Play mode): the same as N on the wall display (BoothSessionControl).
public static class BoothSessionMenu
{
    [MenuItem("GCT600/Wall/New Booth Session (Next Visitors)")]
    static void NewSession()
    {
        var control = Object.FindAnyObjectByType<BoothSessionControl>();
        if (control == null)
        {
            Debug.LogWarning("[BoothSessionMenu] Press Play in AvatarWallDisplay first (WallVirtualWebcam adds BoothSessionControl).");
            return;
        }
        control.RequestNewSession();
    }

    [MenuItem("GCT600/Wall/New Booth Session (Next Visitors)", true)]
    static bool CanRequest() => Application.isPlaying;
}
