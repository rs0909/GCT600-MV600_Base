using System;
using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Video;

// Loops the instructor's demonstration clip of the booth's current target next to the PhotoBoothGuide, until the
// booth moves on to the next target (the move was shot) or the session ends.
//  - Clips: GCT600_Server/photobooth/mocap_template.py renders templates/<target>.mp4 from the poomsae motion
//    capture; photobooth.app serves them at http://<PC>:5000/demo/<target>.mp4 (adb reverse tcp:5000 on the Quest).
//  - Each clip is downloaded when its target comes up and played from the app's cache folder, so new clips need no
//    new build. A target without a clip hides the screen (retried every retrySeconds).
//  - The current target and state come from the guide (booth status channel), so this needs no connection of its own.
[DisallowMultipleComponent]
public sealed class PhotoBoothDemoVideo : MonoBehaviour
{
    public PhotoBoothGuide guide;
    [Tooltip("PC running photobooth.app. QuestBoothPanels sets the relay address (relay.txt) here.")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5000;
    public string urlPath = "demo/";

    [Header("Screen")]
    [Tooltip("Screen height in metres; the width follows the clip.")]
    public float height = 0.8f;
    [Tooltip("Show the instructor like a mirror (his right side on the viewer's right), so visitors copy the move " +
             "with the side the target expects, as the guide's figures do.")]
    public bool mirror = true;
    public Shader shader;
    [Tooltip("Show the clip on its own quad in the scene. Off: the clip only plays into Frame (the wall display " +
             "draws it on screen, WallVirtualWebcam).")]
    public bool showScreen = true;
    [Tooltip("Booth states in which the clip plays (BoothStatusMessage.state).")]
    public string[] playStates = { "matching", "no-template", "cooldown" };
    public float retrySeconds = 5f;

    [Header("Read only")]
    public string status = "";
    [SerializeField] private string playing = "";

    private VideoPlayer player;
    private RenderTexture texture;
    private Renderer screen;
    private Material material;
    private string wanted = "";
    private float nextTry;
    private Coroutine loading;

    /// <summary>The clip's current picture while one loops, else null (not mirrored: see `mirror`).</summary>
    public Texture Frame => playing.Length > 0 && texture != null ? texture : null;

    private void Awake()
    {
        var quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        quad.name = "DemoScreen";
        Destroy(quad.GetComponent<Collider>());
        quad.transform.SetParent(transform, false);
        screen = quad.GetComponent<Renderer>();
        screen.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        Shader s = shader != null ? shader : Shader.Find("Universal Render Pipeline/Unlit");
        material = new Material(s != null ? s : Shader.Find("Unlit/Texture"));
        screen.sharedMaterial = material;
        screen.enabled = false;

        player = gameObject.AddComponent<VideoPlayer>();
        player.playOnAwake = false;
        player.isLooping = true;
        player.source = VideoSource.Url;
        player.renderMode = VideoRenderMode.RenderTexture;
        player.audioOutputMode = VideoAudioOutputMode.None;
        player.skipOnDrop = true;
        player.errorReceived += (p, message) =>
        {
            status = $"video error ({message})";
            Debug.LogWarning("[PhotoBoothDemoVideo] " + status, this);
            Hide();
            playing = "";
            nextTry = Time.unscaledTime + retrySeconds;
        };
        SetTexture(480, 640);
    }

    private void OnDestroy()
    {
        if (texture != null) texture.Release();
    }

    private void Update()
    {
        BoothStatusMessage s = guide != null ? guide.LatestStatus : null;
        string target = s != null && Array.IndexOf(playStates, s.state) >= 0 && !string.IsNullOrEmpty(s.target)
            ? s.target : "";
        if (target != wanted)
        {
            wanted = target;
            nextTry = 0f;
            if (loading != null) { StopCoroutine(loading); loading = null; }
            if (target.Length == 0)
            {
                player.Stop();
                playing = "";
                Hide();
                status = s == null ? "waiting for the booth" : $"no clip in state '{s.state}'";
            }
        }
        if (wanted.Length > 0 && playing != wanted && loading == null && Time.unscaledTime >= nextTry)
            loading = StartCoroutine(Load(wanted));
    }

    private IEnumerator Load(string target)
    {
        string url = $"http://{serverAddress}:{serverPort}/{urlPath}{UnityWebRequest.EscapeURL(target)}.mp4";
        // One file per component: the wall display runs two of these (A and B), often on the same target, and one
        // cannot overwrite the clip the other is playing.
        string file = Path.Combine(Application.temporaryCachePath, $"booth_demo_{GetInstanceID()}_{target}.mp4");
        status = $"downloading {url}";
        player.Stop();
        using (var request = UnityWebRequest.Get(url))
        {
            try
            {
                request.downloadHandler = new DownloadHandlerFile(file) { removeFileOnAbort = true };
            }
            catch (ArgumentException e)  // e.g. the disk is full or the file is held open; try again later
            {
                status = $"could not write {file} ({e.Message}); retrying";
                Debug.LogWarning("[PhotoBoothDemoVideo] " + status, this);
                nextTry = Time.unscaledTime + retrySeconds;
                loading = null;
                yield break;
            }
            request.timeout = 10;
            yield return request.SendWebRequest();
            if (request.result != UnityWebRequest.Result.Success)
            {
                status = $"no clip for '{target}' ({request.responseCode} {request.error}); retrying";
                Hide();
                playing = "";
                nextTry = Time.unscaledTime + retrySeconds;
                loading = null;
                yield break;
            }
        }

        player.url = "file://" + file;
        player.Prepare();
        float deadline = Time.unscaledTime + 5f;
        while (!player.isPrepared && Time.unscaledTime < deadline) yield return null;
        if (!player.isPrepared)
        {
            status = $"could not open the clip for '{target}'";
            nextTry = Time.unscaledTime + retrySeconds;
            loading = null;
            yield break;
        }
        SetTexture((int)player.width, (int)player.height);
        player.Play();
        playing = target;
        screen.enabled = showScreen;
        status = $"looping '{target}' ({player.length:F1} s, {player.width}x{player.height})";
        loading = null;
    }

    private void SetTexture(int width, int heightPx)
    {
        if (width <= 0 || heightPx <= 0) return;
        if (texture == null || texture.width != width || texture.height != heightPx)
        {
            if (texture != null) texture.Release();
            texture = new RenderTexture(width, heightPx, 0) { name = "DemoClip" };
            player.targetTexture = texture;
        }
        material.mainTexture = texture;
        if (material.HasProperty("_BaseMap")) material.SetTexture("_BaseMap", texture);
        Vector2 scale = mirror ? new Vector2(-1f, 1f) : Vector2.one;
        Vector2 offset = mirror ? new Vector2(1f, 0f) : Vector2.zero;
        material.mainTextureScale = scale;
        material.mainTextureOffset = offset;
        if (material.HasProperty("_BaseMap"))
        {
            material.SetTextureScale("_BaseMap", scale);
            material.SetTextureOffset("_BaseMap", offset);
        }
        screen.transform.localScale = new Vector3(height * width / heightPx, height, 1f);
    }

    private void Hide()
    {
        if (screen != null) screen.enabled = false;
    }
}
