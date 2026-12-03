using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;

// Wall PC: renders the team's avatar (humanoidPrefab, e.g. Student) in the pose of every photo booth result and
// uploads the PNG to the booth's souvenir server (GCT600_Server/photobooth/souvenir.py, POST /render), which puts
// the participant's chosen ones next to their photos.
// A = the MediaPipe result ("preview"), B = the EgoExoMoCap result ("refined"); one image per person and stage.
// Listens to the PhotoPoseReceiver it is given, so it needs no relay connection of its own.
// The avatar is posed in a staging spot far below the scene and filmed by its own camera (transparent background)
// from the webcam's direction (camera.json), so it matches the photo; without it, from the person's front.
public sealed class SouvenirRenderer : MonoBehaviour
{
    public PhotoPoseReceiver receiver;
    [Tooltip("The avatar to pose (a Humanoid model). Empty: the receiver's humanoidPrefab.")]
    public GameObject humanoidPrefab;

    [Header("Souvenir server")]
    [Tooltip("The PC running photobooth.app with \"souvenir\" enabled.")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5080;

    [Header("Image")]
    public int width = 600;
    public int height = 750;
    [Tooltip("Free layer used only by the staging camera.")]
    [Range(0, 31)] public int stagingLayer = 31;
    public Vector3 stagingPosition = new Vector3(0f, -500f, 0f);
    [Tooltip("Space around the body, metres.")]
    public float margin = 0.25f;
    public string cameraFile = BoothCameraFile.DefaultPath;

    [Header("Read only")]
    public string status = "";
    public int uploaded;

    private Camera stagingCamera;
    private Light stagingLight;
    private RenderTexture target;
    private bool haveWebcam;
    private Quaternion webcamRotation = Quaternion.identity;
    private readonly Queue<(PhotoPoseMessage message, PhotoPosePerson person)> pending =
        new Queue<(PhotoPoseMessage, PhotoPosePerson)>();

    private void Awake()
    {
        if (receiver == null) receiver = FindAnyObjectByType<PhotoPoseReceiver>();
        if (humanoidPrefab == null && receiver != null) humanoidPrefab = receiver.humanoidPrefab;
        if (receiver == null || humanoidPrefab == null)
        {
            status = receiver == null ? "No PhotoPoseReceiver." : "No humanoid prefab.";
            Debug.LogError("[SouvenirRenderer] " + status, this);
            enabled = false;
            return;
        }
        if (BoothCameraFile.TryLoad(cameraFile, out var cam, out _)) // true only for a calibrated pose
        {
            haveWebcam = true;
            webcamRotation = cam.rotation;
        }

        var go = new GameObject("SouvenirStagingCamera");
        go.transform.SetParent(transform, false);
        stagingCamera = go.AddComponent<Camera>();
        stagingCamera.enabled = false; // rendered by hand
        stagingCamera.orthographic = true;
        stagingCamera.clearFlags = CameraClearFlags.SolidColor;
        stagingCamera.backgroundColor = new Color(0f, 0f, 0f, 0f);
        stagingCamera.cullingMask = 1 << stagingLayer;
        stagingCamera.nearClipPlane = 0.05f;
        stagingCamera.farClipPlane = 20f;
        target = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32) { antiAliasing = 4 };
        stagingCamera.targetTexture = target;

        var lightGo = new GameObject("SouvenirStagingLight");
        lightGo.transform.SetParent(go.transform, false);
        stagingLight = lightGo.AddComponent<Light>();
        stagingLight.type = LightType.Directional;
        stagingLight.cullingMask = 1 << stagingLayer;
        stagingLight.intensity = 1.1f;

        status = haveWebcam ? "Ready (webcam view)." : "Ready (front view; no calibrated camera.json).";
    }

    private void OnEnable()
    {
        if (receiver != null) receiver.ShotShown += OnShot;
        StartCoroutine(Work());
    }

    private void OnDisable()
    {
        if (receiver != null) receiver.ShotShown -= OnShot;
    }

    private void OnDestroy()
    {
        if (target != null) target.Release();
    }

    private void OnShot(PhotoPoseMessage message)
    {
        if (message == null || message.shot < 0 || message.people == null) return;
        foreach (var person in message.people)
            if (person != null && person.Count > 0) pending.Enqueue((message, person));
    }

    private IEnumerator Work()
    {
        while (true)
        {
            if (pending.Count == 0)
            {
                yield return null;
                continue;
            }
            var (message, person) = pending.Dequeue();
            byte[] png = Render(person);
            if (png == null) continue;
            string variant = message.stage == "refined" ? "B" : "A";
            string url = $"http://{serverAddress}:{serverPort}/render?session={UnityWebRequest.EscapeURL(message.session)}" +
                         $"&shot={message.shot}&slot={UnityWebRequest.EscapeURL(person.slot)}&variant={variant}";
            using (var request = new UnityWebRequest(url, UnityWebRequest.kHttpVerbPOST))
            {
                request.uploadHandler = new UploadHandlerRaw(png) { contentType = "image/png" };
                request.downloadHandler = new DownloadHandlerBuffer();
                request.timeout = 5;
                yield return request.SendWebRequest();
                if (request.result == UnityWebRequest.Result.Success)
                {
                    uploaded++;
                    status = $"Uploaded shot {message.shot + 1} {person.slot} {variant}";
                }
                else
                {
                    status = $"Upload failed ({request.error}); is the booth running with \"souvenir\" enabled?";
                    Debug.LogWarning("[SouvenirRenderer] " + status, this);
                }
            }
        }
    }

    // Poses a fresh avatar at the staging spot and renders it; null when the pose cannot be applied.
    private byte[] Render(PhotoPosePerson person)
    {
        if (!person.TryGet("left_hip", out Vector3 lHip) || !person.TryGet("right_hip", out Vector3 rHip)) return null;
        Vector3 offset = stagingPosition - (lHip + rHip) * 0.5f; // reference space -> staging, hips at the spot

        GameObject model = Instantiate(humanoidPrefab, stagingPosition, Quaternion.identity);
        try
        {
            foreach (var behaviour in model.GetComponentsInChildren<MonoBehaviour>()) behaviour.enabled = false;
            Animator animator = model.GetComponentInChildren<Animator>();
            bool posed = HumanoidPhotoPoser.Apply(animator, name =>
                person.TryGet(name, out Vector3 p) ? p + offset : (Vector3?)null, false);
            if (animator != null) animator.enabled = false;
            if (!posed)
            {
                status = $"Could not pose {humanoidPrefab.name} for {person.slot}";
                return null;
            }
            foreach (var t in model.GetComponentsInChildren<Transform>(true)) t.gameObject.layer = stagingLayer;
            foreach (var skin in model.GetComponentsInChildren<SkinnedMeshRenderer>()) skin.updateWhenOffscreen = true;

            Bounds bounds = JointBounds(person, offset);
            Vector3 view = ViewDirection(person);
            Quaternion look = Quaternion.LookRotation(view, Vector3.up);
            Vector3 centre = bounds.center;
            // Size of the bounds as seen along `view`.
            Vector3 right = look * Vector3.right, up = look * Vector3.up;
            float halfW = 0f, halfH = 0f;
            foreach (Vector3 corner in Corners(bounds))
            {
                Vector3 d = corner - centre;
                halfW = Mathf.Max(halfW, Mathf.Abs(Vector3.Dot(d, right)));
                halfH = Mathf.Max(halfH, Mathf.Abs(Vector3.Dot(d, up)));
            }
            float aspect = (float)width / height;
            stagingCamera.orthographicSize = Mathf.Max(halfH, halfW / aspect) + margin;
            stagingCamera.transform.SetPositionAndRotation(centre - view * 5f, look);
            stagingLight.transform.rotation = Quaternion.LookRotation(view + Vector3.down * 0.6f + right * 0.3f);

            stagingCamera.Render();
            var previous = RenderTexture.active;
            RenderTexture.active = target;
            var image = new Texture2D(width, height, TextureFormat.RGBA32, false);
            image.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            image.Apply();
            RenderTexture.active = previous;
            byte[] png = image.EncodeToPNG();
            Destroy(image);
            return png;
        }
        finally
        {
            Destroy(model);
        }
    }

    // Looking the way the webcam looks (so the avatar matches the photo), else at the person's front.
    private Vector3 ViewDirection(PhotoPosePerson person)
    {
        if (haveWebcam)
        {
            Vector3 flat = Vector3.ProjectOnPlane(webcamRotation * Vector3.forward, Vector3.up);
            if (flat.sqrMagnitude > 1e-6f) return flat.normalized;
        }
        if (person.TryGet("left_shoulder", out Vector3 l) && person.TryGet("right_shoulder", out Vector3 r))
        {
            Vector3 facing = Vector3.Cross(r - l, Vector3.up); // the way the person faces
            if (facing.sqrMagnitude > 1e-6f) return -facing.normalized; // the camera looks back at them
        }
        return Vector3.forward;
    }

    private static Bounds JointBounds(PhotoPosePerson person, Vector3 offset)
    {
        var bounds = new Bounds(person.Position(0) + offset, Vector3.zero);
        for (int i = 1; i < person.Count; i++) bounds.Encapsulate(person.Position(i) + offset);
        bounds.Expand(new Vector3(0.1f, 0.15f, 0.1f)); // the head above the ears, hands and feet past the joints
        return bounds;
    }

    private static IEnumerable<Vector3> Corners(Bounds b)
    {
        for (int i = 0; i < 8; i++)
            yield return b.center + Vector3.Scale(b.extents,
                new Vector3((i & 1) == 0 ? -1 : 1, (i & 2) == 0 ? -1 : 1, (i & 4) == 0 ? -1 : 1));
    }
}
