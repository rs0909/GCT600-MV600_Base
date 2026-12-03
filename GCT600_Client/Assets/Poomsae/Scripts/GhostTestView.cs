using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR;

// Desktop test run of the instructor ghost (no headset): moves the desktop preview camera around the player
// and shows what the ghost is doing.
//   1  front, as the wall sees it      2  side      3  first person (the visitor's eyes)      4  three-quarter
//   H  hide / show the player's body   N  next shot (PoomsaeGuide)   [ ]  slower / faster demo
// With a headset active it does nothing.
public sealed class GhostTestView : MonoBehaviour
{
    public InstructorGhost ghost;
    [Tooltip("Eye height of the first-person view, in metres above the floor.")]
    public float eyeHeight = 1.62f;
    public int view = 1;
    [Tooltip("Move to the next shot every this many seconds (the idle Editor body never matches). 0 = off.")]
    public float cycleSeconds = 10f;

    private PoomsaeGuide guide;
    private float shownAt;
    private int lastShot = -1;

    private Renderer[] playerRenderers;
    private bool playerHidden;
    private GUIStyle style;

    private void Start()
    {
        if (ghost == null) ghost = FindFirstObjectByType<InstructorGhost>();
        if (ghost != null && ghost.player != null) playerRenderers = ghost.player.GetComponentsInChildren<Renderer>();
        guide = FindFirstObjectByType<PoomsaeGuide>();
    }

    private void Update()
    {
        if (XRSettings.isDeviceActive || ghost == null || guide == null || cycleSeconds <= 0f) return;
        if (ghost.Current != lastShot) { lastShot = ghost.Current; shownAt = Time.time; }
        if (Time.time - shownAt > cycleSeconds) guide.Show(ghost.Current + 1);
    }

    private void LateUpdate()
    {
        if (XRSettings.isDeviceActive || ghost == null || ghost.player == null) return;
        var kb = Keyboard.current;
        if (kb != null)
        {
            if (kb.digit1Key.wasPressedThisFrame) view = 1;
            if (kb.digit2Key.wasPressedThisFrame) view = 2;
            if (kb.digit3Key.wasPressedThisFrame) view = 3;
            if (kb.digit4Key.wasPressedThisFrame) view = 4;
            if (kb.hKey.wasPressedThisFrame) SetPlayerHidden(!playerHidden);
            if (kb.leftBracketKey.wasPressedThisFrame) ghost.demoSpeed = Mathf.Max(0.1f, ghost.demoSpeed - 0.1f);
            if (kb.rightBracketKey.wasPressedThisFrame) ghost.demoSpeed = Mathf.Min(1.5f, ghost.demoSpeed + 0.1f);
        }

        Transform body = ghost.player.transform;
        Vector3 hips = ghost.player.GetBoneTransform(HumanBodyBones.Hips).position;
        Vector3 fwd = ghost.faceToward != null
            ? Vector3.ProjectOnPlane(ghost.faceToward.position - body.position, Vector3.up).normalized
            : body.forward;
        Vector3 right = Vector3.Cross(Vector3.up, fwd);
        Vector3 floor = new Vector3(hips.x, body.position.y, hips.z);
        Vector3 look = floor + Vector3.up * 1.0f;
        Vector3 pos;
        float fov = 60f;
        switch (view)
        {
            case 1: pos = floor + fwd * 0.95f + Vector3.up * 1.1f; fov = 90f; break;       // in front, between wall and visitor
            case 2: pos = floor - right * 1.8f + Vector3.up * 1.1f; fov = 70f; break;
            case 3:                                                                          // the visitor's eyes, looking ahead and a bit down
                pos = floor + Vector3.up * eyeHeight + fwd * 0.09f;
                look = pos + fwd * 1f + Vector3.down * 0.45f;
                fov = 90f;
                break;
            default: pos = floor + fwd * 0.85f - right * 1.1f + Vector3.up * 1.4f; fov = 80f; break; // between wall and visitor, off to the left
        }
        transform.position = pos;
        transform.LookAt(look);
        var cam = GetComponent<Camera>();
        if (cam != null) cam.fieldOfView = fov;
    }

    private void SetPlayerHidden(bool hide)
    {
        playerHidden = hide;
        if (playerRenderers == null) return;
        foreach (var r in playerRenderers) if (r != null) r.enabled = !hide;
    }

    private void OnGUI()
    {
        if (XRSettings.isDeviceActive || ghost == null) return;
        style ??= new GUIStyle(GUI.skin.box) { fontSize = 16, alignment = TextAnchor.UpperLeft, richText = true, padding = new RectOffset(12, 12, 10, 10) };
        var pose = ghost.Pose;
        int count = ghost.sequence != null ? ghost.sequence.poses.Count : 0;
        string[] names = { "", "front (wall)", "side", "first person", "three-quarter" };
        string text = pose == null ? "No pose" :
            $"<b>Shot {ghost.Current + 1} / {count}   {pose.label}</b>\n" +
            $"{(pose.mode == PoomsaeSequence.Mode.Hold ? "hold" : "kick (repeats)")}   {(ghost.AtPose ? "<color=#7CFC9A>at pose</color>" : "moving")}   " +
            $"match {ghost.Score:0.00}   speed {ghost.demoSpeed:0.0}\n" +
            $"<size=13>view: {names[Mathf.Clamp(view, 1, 4)]}    1 front  2 side  3 first person  4 3/4    H body  N next  [ ] speed</size>";
        GUI.Box(new Rect(16, 16, 620, 86), text, style);
    }
}
