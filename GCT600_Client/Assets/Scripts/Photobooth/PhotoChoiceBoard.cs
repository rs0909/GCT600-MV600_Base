using System.Collections.Generic;
using UnityEngine;

// Lays out the photo booth results as a choice board for PhotoPoseReceiver (no change to it is needed):
//
//            A안           B안
//      1   [MediaPipe]   [EgoExoMoCap]     <- shot 1
//      2   [MediaPipe]   [EgoExoMoCap]     <- shot 2
//
// At Awake it builds one row anchor per shot and points the receiver at them (Strip layout, refined side by
// side), so each shot's MediaPipe result stands in column A and its EgoExoMoCap result in column B. The people
// are turned so that whoever faced the webcam faces this scene's viewer, using the webcam calibration
// (camera.json); without it they keep the Quest reference orientation. Put it next to PhotoPoseReceiver.
public sealed class PhotoChoiceBoard : MonoBehaviour
{
    [Tooltip("Empty: the PhotoPoseReceiver on this object, else the first one in the scene.")]
    public PhotoPoseReceiver receiver;

    [Header("Layout (world)")]
    [Tooltip("Optional: the board follows this transform (bottom centre; +x to the right, faces -z). " +
             "Empty: boardCentre, facing the default camera (-z).")]
    public Transform boardAnchor;
    [Tooltip("Bottom centre of the board when boardAnchor is empty. Default: right of the wall, " +
             "mirroring the pose guide on the left.")]
    public Vector3 boardCentre = new Vector3(1.9f, 0f, -2.6f);
    [Tooltip("Number of rows (shots); later shots reuse the rows from the top.")]
    public int rows = 2;
    [Tooltip("Size of the people on the board (1 = life size).")]
    public float figureScale = 0.55f;
    public float columnSpacing = 1.0f;
    public float rowSpacing = 1.15f;

    [Header("Labels")]
    public string labelA = "A안";
    public string labelB = "B안";
    public bool showRowNumbers = true;
    public Color labelColor = Color.white;
    public float characterSize = 0.03f;

    [Header("Facing")]
    [Tooltip("camera.json; a relative path starts at the Unity project folder.")]
    public string cameraFile = BoothCameraFile.DefaultPath;

    [Header("Read only")]
    public string status = "";

    private const float PersonHeight = 1.8f; // metres at life size, for placing the labels

    private Transform board;
    private readonly List<Transform> rowAnchors = new List<Transform>();

    private void Awake()
    {
        if (receiver == null) receiver = GetComponent<PhotoPoseReceiver>();
        if (receiver == null) receiver = FindAnyObjectByType<PhotoPoseReceiver>();
        if (receiver == null)
        {
            status = "No PhotoPoseReceiver in the scene.";
            Debug.LogError($"[PhotoChoiceBoard] {status}", this);
            enabled = false;
            return;
        }

        board = new GameObject("PhotoChoiceBoard").transform;
        if (boardAnchor != null) board.SetParent(boardAnchor, false);
        else board.SetPositionAndRotation(boardCentre, Quaternion.identity);

        // Reference space -> board: whoever faced the webcam faces the viewer (board -z).
        Quaternion facing = Quaternion.identity;
        if (BoothCameraFile.TryLoad(cameraFile, out var cam, out string error) && cam.FlatForward.sqrMagnitude > 1e-6f)
        {
            facing = Quaternion.Euler(0f, Vector3.SignedAngle(cam.FlatForward, Vector3.forward, Vector3.up), 0f);
            status = "People turned to face the viewer (webcam calibration).";
        }
        else
        {
            status = (error ?? "The webcam looks straight down.") + " People keep the Quest orientation.";
            Debug.LogWarning($"[PhotoChoiceBoard] {status}", this);
        }

        int count = Mathf.Max(1, rows);
        float columnA = -columnSpacing / 2f;
        for (int r = 0; r < count; r++)
        {
            var anchor = new GameObject($"Row_{r + 1}").transform;
            anchor.SetParent(board, false);
            anchor.localPosition = new Vector3(columnA, (count - 1 - r) * rowSpacing, 0f);
            anchor.localRotation = facing;
            anchor.localScale = Vector3.one * figureScale;
            rowAnchors.Add(anchor);
            if (showRowNumbers) // beside the figures, about chest high
                MakeLabel($"{r + 1}", new Vector3(columnA - 0.6f * columnSpacing,
                                                  (count - 1 - r) * rowSpacing + PersonHeight * figureScale * 0.5f, 0f));
        }
        float top = (count - 1) * rowSpacing + PersonHeight * figureScale + 0.1f;
        MakeLabel(labelA, new Vector3(columnA, top, 0f));
        MakeLabel(labelB, new Vector3(columnA + columnSpacing, top, 0f));

        receiver.layout = PhotoPoseReceiver.Layout.Strip;
        receiver.refinedDisplay = PhotoPoseReceiver.RefinedDisplay.SideBySide;
        receiver.stripAnchors = rowAnchors.ToArray();
        // refinedOffset is in the row anchor's axes (turned and scaled): one column to the right on the board.
        receiver.refinedOffset = Quaternion.Inverse(facing) * new Vector3(columnSpacing / figureScale, 0f, 0f);
        Debug.Log($"[PhotoChoiceBoard] {count} rows at {board.position}; {status}", this);
    }

    private void MakeLabel(string text, Vector3 localPosition)
    {
        var go = new GameObject("Label_" + text);
        go.transform.SetParent(board, false);
        go.transform.localPosition = localPosition;
        var mesh = go.AddComponent<TextMesh>();
        Font font = LabelFont();
        mesh.font = font;
        go.GetComponent<MeshRenderer>().sharedMaterial = font.material;
        mesh.fontSize = 80;
        mesh.characterSize = characterSize;
        mesh.anchor = TextAnchor.LowerCenter;
        mesh.alignment = TextAlignment.Center;
        mesh.color = labelColor;
        mesh.text = text;
    }

    private static Font cachedFont;

    // Hangul needs an OS font; Malgun Gothic ships with Windows. Falls back to Unity's built-in font.
    private static Font LabelFont()
    {
        if (cachedFont != null) return cachedFont;
        try { cachedFont = Font.CreateDynamicFontFromOSFont(new[] { "Malgun Gothic", "맑은 고딕", "Arial" }, 80); }
        catch { cachedFont = null; }
        if (cachedFont == null) cachedFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        return cachedFont;
    }
}
