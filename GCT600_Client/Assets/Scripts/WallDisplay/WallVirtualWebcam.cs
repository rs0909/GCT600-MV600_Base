using System.IO;
using UnityEngine;

// Wall display "virtual webcam": the screen shows the room from where the real webcam hangs, looking at the
// participants' avatars, mirrored like a mirror, with the pose guide on the left and the A/B board on the right.
//  - Camera pose: camera.json (photobooth calibrate_pose) in the Quest reference space, placed in this scene by
//    CalibratedDisplayOrigin.origin, so the virtual camera sits on the real one (height and tilt included).
//    Without a calibration: the webcam spot, `fallbackHeight` up, looking level.
//  - Horizontal field of view `horizontalFov` (wider than the real ~38 deg so two people fit), any screen aspect.
//  - The picture is mirrored when drawn (IMGUI texture coordinates), so the 3D scene, culling and text stay normal.
//  - The guide and the board are moved to their own layers and filmed by their own orthographic cameras; they
//    appear only as the side panels, not in the room view. Text in them stays readable (not mirrored).
// The scene's own Main Camera keeps rendering but sees nothing (`blankCamera`), so the display always has a camera.
//  - Camera adjust: positionOffset / yawOffset / pitchOffset move the view from the calibrated pose (live in Play;
//    to keep values set in Play: the component's ⋮ menu > Copy Component, stop, ⋮ > Paste Component Values).
//  - Instructor demos (demoA / demoB set): instead of the side panels, each participant's instructor clip of their
//    current move is drawn small in the top corner on their side of the picture; the guides and board are not shown.
public sealed class WallVirtualWebcam : MonoBehaviour
{
    public CalibratedDisplayOrigin displayOrigin;
    public string cameraFile = BoothCameraFile.DefaultPath;
    [Range(20f, 120f)] public float horizontalFov = 60f;
    public bool mirror = true;
    public float fallbackHeight = 1.33f;

    [Header("Camera adjust (from the calibrated pose)")]
    [Tooltip("Metres along the camera's own axes: x = right, y = up, z = forward (towards the participants).")]
    public Vector3 positionOffset = Vector3.zero;
    [Tooltip("Degrees, + turns the view right (room-wise; the screen is mirrored).")]
    [Range(-45f, 45f)] public float yawOffset = 0f;
    [Tooltip("Degrees, + tilts the view down.")]
    [Range(-30f, 30f)] public float pitchOffset = 0f;

    [Header("Instructor demos (replace the side panels when set)")]
    public PhotoBoothDemoVideo demoA;
    public PhotoBoothDemoVideo demoB;
    [Tooltip("Each clip goes to the top corner on its participant's side of the picture (else A left, B right).")]
    public WallAvatarChoice avatarA;
    public WallAvatarChoice avatarB;
    [Tooltip("Clip height as a fraction of the screen height.")]
    [Range(0.08f, 0.5f)] public float demoHeight = 0.24f;
    public Color demoFrame = new Color(0.06f, 0.06f, 0.08f, 0.85f);

    [Header("Side panels")]
    public PhotoBoothGuide guide;
    public PhotoChoiceBoard board;
    [Tooltip("Optional second guide (slot B): shown on the right instead of the board, so the wall shows what pose " +
             "each participant is doing (the left guide shows slot A).")]
    public PhotoBoothGuide guideB;
    [Tooltip("Panels in the top corners (else centred vertically at the sides).")]
    public bool panelsAtTop = true;
    [Range(0.1f, 0.5f)] public float panelWidth = 0.26f;
    [Range(0.3f, 1f)] public float panelMaxHeight = 0.8f;
    [Range(0, 31)] public int guideLayer = 29;
    [Range(0, 31)] public int boardLayer = 30;
    [Tooltip("Free layer for the A/B board when it is not a panel (guideB set): its receiver keeps running for the " +
             "souvenir, but the room view does not show it.")]
    [Range(0, 31)] public int unusedBoardLayer = 28;
    [Tooltip("Layers the room view never shows (the souvenir staging layer).")]
    public LayerMask hiddenLayers = 1 << 31;
    public Color panelBackground = new Color(0.06f, 0.06f, 0.08f, 1f);
    [Tooltip("Hide the pose streams' landmark spheres (StreamManager's own clients draw them at the wall quads); " +
             "the avatars show the poses.")]
    public bool hidePoseLandmarks = true;

    [Header("Screen")]
    [Tooltip("The scene's display camera: kept on, culling nothing, so the screen is cleared every frame.")]
    public Camera blankCamera;

    [Header("Read only")]
    public string status = "";

    private Camera view, guideCam, boardCam;
    private RenderTexture viewTex, guideTex, boardTex;
    private Rect guideRect, boardRect;
    private bool havePose;
    private Vector3 webcamPosition;
    private Quaternion webcamRotation = Quaternion.identity;
    private float nextCheck;
    private System.DateTime fileTime;

    void Start()
    {
        // N on the wall display starts the next visitors' booth session (BoothSessionControl).
        if (GetComponent<BoothSessionControl>() == null) gameObject.AddComponent<BoothSessionControl>();
        view = MakeCamera("VirtualWebcam", false);
        view.cullingMask = ~((1 << guideLayer) | (1 << boardLayer) | (1 << unusedBoardLayer) | hiddenLayers.value);
        view.clearFlags = CameraClearFlags.Skybox;
        view.nearClipPlane = 0.05f;
        view.farClipPlane = 50f;
        guideCam = MakeCamera("GuidePanelCamera", true);
        guideCam.cullingMask = 1 << guideLayer;
        boardCam = MakeCamera("BoardPanelCamera", true);
        boardCam.cullingMask = 1 << boardLayer;
        if (blankCamera != null)
        {
            blankCamera.cullingMask = 0;
            blankCamera.clearFlags = CameraClearFlags.SolidColor;
            blankCamera.backgroundColor = Color.black;
        }
        LoadPose();
    }

    void OnDestroy()
    {
        foreach (var t in new[] { viewTex, guideTex, boardTex })
            if (t != null) t.Release();
    }

    Camera MakeCamera(string name, bool panel)
    {
        var go = new GameObject(name);
        go.transform.SetParent(transform, false);
        var cam = go.AddComponent<Camera>();
        cam.enabled = true;
        cam.depth = -10; // before the display camera; they draw into textures only
        if (panel)
        {
            cam.orthographic = true;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = panelBackground;
            cam.nearClipPlane = 0.01f;
            cam.farClipPlane = 40f;
        }
        return cam;
    }

    void LoadPose()
    {
        string full = BoothCameraFile.FullPath(cameraFile);
        fileTime = File.Exists(full) ? File.GetLastWriteTimeUtc(full) : default;
        havePose = BoothCameraFile.TryLoad(cameraFile, out var pose, out string error);
        if (havePose)
        {
            webcamPosition = pose.position;
            webcamRotation = pose.rotation;
            status = "Virtual webcam on the calibrated webcam pose.";
        }
        else status = (error ?? "No calibration.") + " Virtual webcam at the webcam spot.";
    }

    void LateUpdate()
    {
        float now = Time.unscaledTime;
        if (now >= nextCheck)
        {
            nextCheck = now + 0.5f;
            string full = BoothCameraFile.FullPath(cameraFile);
            if (File.Exists(full) && File.GetLastWriteTimeUtc(full) != fileTime) LoadPose(); // re-calibrated
            if (hidePoseLandmarks) HideLandmarks();
        }
        AssignLayers(); // every frame: new shots appear on the board and must not flash into the room view
        PlaceView();
        EnsureTexture(ref viewTex, view, Screen.width, Screen.height);
        bool demos = DemoMode;
        guideCam.enabled = !demos;
        boardCam.enabled = !demos;
        if (demos) return;
        if (guide != null) guideRect = FramePanel(guideCam, guide.transform, ref guideTex, left: true);
        Transform boardRoot = RightRoot();
        if (boardRoot != null) boardRect = FramePanel(boardCam, boardRoot, ref boardTex, left: false);
    }

    bool DemoMode => demoA != null || demoB != null;

    void PlaceView()
    {
        Transform origin = displayOrigin != null ? displayOrigin.origin : null;
        Vector3 position;
        Quaternion rotation;
        if (havePose && origin != null)
        {
            position = origin.TransformPoint(webcamPosition);
            rotation = origin.rotation * webcamRotation;
        }
        else if (displayOrigin != null && displayOrigin.webcam != null)
        {
            Transform spot = displayOrigin.webcam;
            Vector3 forward = Vector3.ProjectOnPlane(spot.forward, Vector3.up);
            position = spot.position + Vector3.up * fallbackHeight;
            rotation = Quaternion.LookRotation(forward.sqrMagnitude > 1e-6f ? forward : Vector3.back, Vector3.up);
        }
        else
        {
            position = transform.position;
            rotation = transform.rotation;
        }
        // Adjustments: shift along the camera's own axes, then turn about the world vertical and the camera's right.
        position += rotation * positionOffset;
        rotation = Quaternion.AngleAxis(yawOffset, Vector3.up) * rotation;
        rotation = Quaternion.AngleAxis(pitchOffset, rotation * Vector3.right) * rotation;
        view.transform.SetPositionAndRotation(position, rotation);
        float aspect = Screen.height > 0 ? (float)Screen.width / Screen.height : 16f / 9f;
        float h = horizontalFov * Mathf.Deg2Rad;
        view.fieldOfView = 2f * Mathf.Atan(Mathf.Tan(h / 2f) / aspect) * Mathf.Rad2Deg; // vertical
        view.aspect = aspect;
    }

    // The right panel: the second guide when there is one, else the A/B board.
    Transform RightRoot() => guideB != null ? guideB.transform : BoardRoot();

    Transform BoardRoot()
    {
        if (board == null || board.receiver == null || board.receiver.stripAnchors == null ||
            board.receiver.stripAnchors.Length == 0 || board.receiver.stripAnchors[0] == null) return null;
        return board.receiver.stripAnchors[0].parent; // PhotoChoiceBoard's root: rows, labels and shots
    }

    void AssignLayers()
    {
        if (guide != null) SetLayer(guide.transform, guideLayer);
        // The A/B board is not shown (its receiver keeps running for the souvenir): keep it out of the room view.
        if (guideB != null && BoardRoot() != null) SetLayer(BoardRoot(), unusedBoardLayer);
        Transform boardRoot = RightRoot();
        if (boardRoot != null) SetLayer(boardRoot, boardLayer);
    }

    // The spheres (and lines) every pose StreamClient spawns under itself for its landmarks.
    static void HideLandmarks()
    {
        foreach (var client in FindObjectsByType<StreamClient>(FindObjectsSortMode.None))
            foreach (var r in client.GetComponentsInChildren<Renderer>(true))
                if (r.enabled) r.enabled = false;
    }

    static void SetLayer(Transform root, int layer)
    {
        foreach (var t in root.GetComponentsInChildren<Transform>(true))
            if (t.gameObject.layer != layer) t.gameObject.layer = layer;
    }

    // Points an orthographic camera at the renderers under `root` (looking along root's +z, the side its viewer
    // sees) and returns the panel's screen rectangle, sized to the content.
    Rect FramePanel(Camera cam, Transform root, ref RenderTexture tex, bool left)
    {
        Renderer[] renderers = root.GetComponentsInChildren<Renderer>();
        Quaternion look = root.rotation;
        Vector3 right = look * Vector3.right, up = look * Vector3.up;
        bool any = false;
        Bounds b = default;
        foreach (var r in renderers)
        {
            if (!r.enabled) continue;
            if (!any) { b = r.bounds; any = true; }
            else b.Encapsulate(r.bounds);
        }
        if (!any) b = new Bounds(root.position + up, Vector3.one);
        float halfW = 0.3f, halfH = 0.3f;
        for (int i = 0; i < 8; i++)
        {
            Vector3 corner = b.center + Vector3.Scale(b.extents,
                new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
            Vector3 d = corner - b.center;
            halfW = Mathf.Max(halfW, Mathf.Abs(Vector3.Dot(d, right)));
            halfH = Mathf.Max(halfH, Mathf.Abs(Vector3.Dot(d, up)));
        }
        halfW *= 1.08f;
        halfH *= 1.08f;
        float width = Screen.width * panelWidth;
        float height = Mathf.Min(Screen.height * panelMaxHeight, width * halfH / halfW);
        width = height * halfW / halfH;
        EnsureTexture(ref tex, cam, Mathf.Max(16, (int)width), Mathf.Max(16, (int)height));
        cam.aspect = halfW / halfH;
        cam.orthographicSize = halfH;
        cam.transform.SetPositionAndRotation(b.center - (look * Vector3.forward) * 20f, look);
        float margin = Screen.height * 0.03f;
        float x = left ? margin : Screen.width - width - margin;
        return new Rect(x, panelsAtTop ? margin : (Screen.height - height) * 0.45f, width, height);
    }

    static void EnsureTexture(ref RenderTexture tex, Camera cam, int w, int h)
    {
        if (tex != null && tex.width == w && tex.height == h) return;
        if (tex != null)
        {
            cam.targetTexture = null;
            tex.Release();
        }
        tex = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32) { antiAliasing = 2 };
        cam.targetTexture = tex;
    }

    void OnGUI()
    {
        if (Event.current.type != EventType.Repaint) return;
        GUI.depth = 10; // behind other overlays (the souvenir QR codes)
        if (viewTex != null)
            GUI.DrawTextureWithTexCoords(new Rect(0, 0, Screen.width, Screen.height), viewTex,
                                         mirror ? new Rect(1, 0, -1, 1) : new Rect(0, 0, 1, 1));
        if (DemoMode)
        {
            DrawDemos();
            return;
        }
        if (guide != null && guideTex != null) GUI.DrawTexture(guideRect, guideTex);
        if (RightRoot() != null && boardTex != null) GUI.DrawTexture(boardRect, boardTex);
    }

    void DrawDemos()
    {
        float xA = ScreenX(avatarA), xB = ScreenX(avatarB);
        bool aLeft = true, bLeft = false;
        if (!float.IsNaN(xA) && !float.IsNaN(xB)) { aLeft = xA <= xB; bLeft = !aLeft; }
        else if (!float.IsNaN(xA)) { aLeft = xA < 0.5f; bLeft = !aLeft; }
        else if (!float.IsNaN(xB)) { bLeft = xB < 0.5f; aLeft = !bLeft; }
        DrawDemo(demoA, aLeft);
        DrawDemo(demoB, bLeft);
    }

    // Where a participant's avatar is across the (mirrored) screen, 0 = left .. 1 = right; NaN when not in view.
    float ScreenX(WallAvatarChoice choice)
    {
        GameObject avatar = choice != null ? choice.Current : null;
        if (avatar == null || !avatar.activeInHierarchy || view == null) return float.NaN;
        Vector3 v = view.WorldToViewportPoint(avatar.transform.position + Vector3.up);
        if (v.z <= 0f) return float.NaN;
        return mirror ? 1f - v.x : v.x;
    }

    void DrawDemo(PhotoBoothDemoVideo demo, bool left)
    {
        Texture frame = demo != null ? demo.Frame : null;
        if (frame == null || frame.height <= 0) return;
        float h = Screen.height * demoHeight;
        float w = h * frame.width / frame.height;
        float margin = Screen.height * 0.03f, pad = Mathf.Max(3f, h * 0.02f);
        var rect = new Rect(left ? margin : Screen.width - w - margin, margin, w, h);
        Color old = GUI.color;
        GUI.color = demoFrame;
        GUI.DrawTexture(new Rect(rect.x - pad, rect.y - pad, rect.width + 2 * pad, rect.height + 2 * pad),
                        Texture2D.whiteTexture);
        GUI.color = old;
        GUI.DrawTextureWithTexCoords(rect, frame, demo.mirror ? new Rect(1, 0, -1, 1) : new Rect(0, 0, 1, 1));
    }
}
