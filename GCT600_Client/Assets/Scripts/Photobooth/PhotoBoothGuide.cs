using System;
using System.Collections.Generic;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Live guide for the photobooth (GCT600_Server/photobooth/app.py, relay status channel "booth").
// Shows the target pose to copy, each person's current pose with every limb coloured by how well it
// matches, the scores, and the hold progress towards the shot. Taken shots are shown by PhotoPoseReceiver.
[DisallowMultipleComponent]
public sealed class PhotoBoothGuide : MonoBehaviour
{
    // Limbs in the order of photobooth/skeleton.py MATCH_SEGMENTS; index 1 ends at the nose.
    private const int NeckSegment = 1;

    [Header("Relay")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    public string channel = "booth";

    [Tooltip("This headset's Quest slot (QuestBoothPanels sets it). With independent sessions the guide shows " +
             "this participant's own target and progress. Empty: the booth's overall status (wall display).")]
    public string slot = "";

    [Header("Layout")]
    [Tooltip("Feet of the target figure.")]
    public Transform targetAnchor;
    [Tooltip("Feet of person P0 (left in the camera image); P1 stands further along +x, or the other way when mirrored.")]
    public Transform peopleAnchor;
    public float personSpacing = 0.8f;
    [Tooltip("Places reserved for people (P0, P1, ...), so each keeps their place when the other steps away.")]
    public int personSlots = 2;
    [Tooltip("Where the text is drawn. Defaults to above the target.")]
    public Transform textAnchor;
    [Tooltip("Show the figures like a mirror: a raised right arm appears on the viewer's right.")]
    public bool mirror = true;

    [Header("Look")]
    public float lineWidth = 0.035f;
    public float headSize = 0.16f;
    public Color targetColor = new Color(0.35f, 0.75f, 1f);
    public Color goodColor = new Color(0.3f, 0.9f, 0.4f);
    public Color badColor = new Color(1f, 0.35f, 0.3f);
    public Color unknownColor = new Color(0.6f, 0.6f, 0.6f);
    [Tooltip("A limb is drawn as matching when its direction cosine reaches this.")]
    [Range(0f, 1f)] public float segmentThreshold = 0.9f;
    public float characterSize = 0.02f;
    [Tooltip("Seconds without a status message before the guide shows that it is waiting.")]
    public float staleSeconds = 1f;

    [Header("Runtime status")]
    [SerializeField] private string connectionStatus;
    [SerializeField] private string boothState;

    private MetaAvatarRelayConnection connection;
    private bool wasConnected;
    private BoothStatusMessage latest;
    private float latestTime = float.NegativeInfinity;

    /// <summary>The newest booth status, or null while none arrived within staleSeconds (PhotoBoothDemoVideo).</summary>
    public BoothStatusMessage LatestStatus =>
        latest == null || Time.unscaledTime - latestTime > staleSeconds ? null : latest;

    private readonly List<Figure> targetFigures = new List<Figure>();
    private readonly List<Figure> personFigures = new List<Figure>();
    private readonly List<TextMesh> personLabels = new List<TextMesh>();
    private readonly Dictionary<Color, Material> materials = new Dictionary<Color, Material>();
    private TextMesh title;
    private Transform holdBar;
    private Transform holdBack;

    private void OnEnable()
    {
        wasConnected = false;
        try { connection = new MetaAvatarRelayConnection(serverAddress, serverPort, channel, false); }
        catch (Exception ex)
        {
            Debug.LogError($"[PhotoBoothGuide {channel}] " + ex.Message, this);
            enabled = false;
        }
    }

    private void Update()
    {
        connectionStatus = connection?.Status ?? "Stopped";
        bool connected = connection != null && connection.Connected;
        if (connected != wasConnected)
        {
            if (connected) Debug.Log($"[PhotoBoothGuide {channel}] Connected to {serverAddress}:{serverPort}", this);
            else Debug.LogWarning($"[PhotoBoothGuide {channel}] Disconnected ({connectionStatus}). Retrying.", this);
            wasConnected = connected;
        }

        if (connection != null && connection.TryTake(out byte[] packet))
        {
            try
            {
                var decoded = MetaAvatarNetworkProtocol.Decode(packet);
                var message = JsonUtility.FromJson<BoothStatusMessage>(Encoding.UTF8.GetString(decoded.AvatarData));
                if (message == null) throw new FormatException("Empty JSON");
                latest = Localize(message);
                latestTime = Time.unscaledTime;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[PhotoBoothGuide {channel}] Bad message: {ex.Message}", this);
            }
        }

        bool stale = latest == null || Time.unscaledTime - latestTime > staleSeconds;
        boothState = stale ? "waiting" : latest.state;
        Render(stale ? null : latest);
    }

    // Independent sessions: the status as this slot's participant sees it (their target, template, shot count,
    // hold progress); the people stay as they are. Without a slot or slots the message is used as it is.
    private BoothStatusMessage Localize(BoothStatusMessage m)
    {
        if (string.IsNullOrEmpty(slot) || m.slots == null) return m;
        BoothStatusSlot own = Array.Find(m.slots, s => s != null && s.id == slot);
        if (own == null) return m;
        m.target = own.target;
        m.template = own.template;
        m.shot = own.shot;
        if (own.done) m.state = "done";
        else if (m.state == "done") m.state = "matching"; // the other participant may be done, not this one
        BoothStatusPerson me = m.people == null ? null : Array.Find(m.people, p => p != null && p.slot == slot);
        m.hold = me != null ? me.hold : 0f;
        m.score = me != null ? Mathf.Max(0f, me.score) : 0f;
        return m;
    }

    private void Render(BoothStatusMessage m)
    {
        EnsureText();
        if (m == null)
        {
            title.text = $"Waiting for photobooth.app\n(relay {serverAddress}:{serverPort}, channel '{channel}': {connectionStatus})";
            title.color = unknownColor;
            SetHold(0f, badColor);
            ShowFigures(targetFigures, 0);
            ShowFigures(personFigures, 0);
            ShowLabels(0);
            return;
        }

        // Target pose(s).
        int templates = m.template == null ? 0 : m.template.Length;
        ShowFigures(targetFigures, templates);
        for (int t = 0; t < templates; t++)
        {
            Transform anchor = targetAnchor != null ? targetAnchor : transform;
            targetFigures[t].Set(m.template[t], anchor, (t - (templates - 1) * 0.5f) * personSpacing, mirror, _ => targetColor);
        }

        // People in their places: P0 (left in the camera image) first, swapped when mirrored.
        int people = m.people == null ? 0 : m.people.Length;
        ShowFigures(personFigures, people);
        ShowLabels(people);
        Transform peopleRoot = peopleAnchor != null ? peopleAnchor : transform;
        var waitingFor = new List<string>();
        var shotNow = new List<string>();
        for (int i = 0; i < people; i++)
        {
            BoothStatusPerson p = m.people[i];
            string id = string.IsNullOrEmpty(p.id) ? $"P{i}" : p.id;
            int place = PlaceOf(id, i);
            float offset = (mirror ? Mathf.Max(personSlots, place + 1) - 1 - place : place) * personSpacing;
            personFigures[i].Set(p, peopleRoot, offset, mirror, s => SegmentColor(p, s));

            TextMesh label = personLabels[i];
            label.transform.position = peopleRoot.TransformPoint(new Vector3(offset, 2.05f, 0f));
            label.transform.rotation = peopleRoot.rotation;
            string score = p.score < 0 ? "" : $"  {p.score:0.00}";
            label.text = p.taken ? $"{id}{score}\nCLICK!" : $"{id}{score}\n{Bar(p.hold)}";
            label.color = p.taken || p.ok ? goodColor : p.score < 0 ? unknownColor : badColor;
            (p.taken ? shotNow : waitingFor).Add(id);
        }

        var text = new StringBuilder();
        string target = string.IsNullOrEmpty(m.target) ? "-" : m.target;
        text.Append($"{target}   {Mathf.Min(m.shot + 1, m.total)}/{m.total}\n");
        if (m.countdown >= 0f) text.Append($"Saving template in {Mathf.CeilToInt(m.countdown)}");
        else if (m.state == "matching" && shotNow.Count > 0 && waitingFor.Count > 0)
            text.Append($"{string.Join(", ", shotNow)} done - waiting for {string.Join(", ", waitingFor)}");
        else if (m.state == "matching") text.Append(people == 0 ? "Step in front of the camera" :
                                                    m.hold > 0f && m.trigger == "hold" ? "Hold it!" :
                                                    $"Copy the pose ({m.score:0.00} / {m.threshold:0.00})");
        else if (m.state == "cooldown") text.Append("Click! Next pose...");
        else if (m.state == "no-template") text.Append("No template: strike the pose and press R");
        else if (m.state == "done") text.Append("All shots taken (N = new session)");
        else text.Append(m.state);
        title.text = text.ToString();
        title.color = m.hold > 0f || m.state == "cooldown" ? goodColor : Color.white;
        SetHold(m.state == "cooldown" ? 1f : m.hold, goodColor);
    }

    // "P1" -> 1; anything else keeps its position in the message.
    private static int PlaceOf(string id, int fallback) =>
        id.Length > 1 && id[0] == 'P' && int.TryParse(id.Substring(1), out int n) && n >= 0 ? n : fallback;

    private static string Bar(float hold)
    {
        int filled = Mathf.RoundToInt(Mathf.Clamp01(hold) * 10f);
        return "[" + new string('#', filled) + new string('.', 10 - filled) + "]";
    }

    private Color SegmentColor(BoothStatusPerson p, int s)
    {
        if (p.segment_scores == null || s >= p.segment_scores.Length || p.segment_scores[s] < -1.5f) return unknownColor;
        return p.segment_scores[s] >= segmentThreshold ? goodColor : badColor;
    }

    private void ShowFigures(List<Figure> figures, int count)
    {
        while (figures.Count < count) figures.Add(new Figure(transform, this));
        for (int i = 0; i < figures.Count; i++) figures[i].Root.SetActive(i < count);
    }

    private void ShowLabels(int count)
    {
        while (personLabels.Count < count) personLabels.Add(MakeText("Label", 0.8f));
        for (int i = 0; i < personLabels.Count; i++) personLabels[i].gameObject.SetActive(i < count);
    }

    private void EnsureText()
    {
        if (title != null) return;
        title = MakeText("Title", 1f);
        Transform anchor = textAnchor != null ? textAnchor : targetAnchor != null ? targetAnchor : transform;
        title.transform.SetParent(anchor, false);
        title.transform.localPosition = textAnchor != null ? Vector3.zero : new Vector3(0f, 2.35f, 0f);

        holdBack = MakeQuad("HoldBack", new Color(0.25f, 0.25f, 0.25f), title.transform);
        holdBar = MakeQuad("HoldBar", goodColor, title.transform);
    }

    private void SetHold(float hold, Color color)
    {
        const float width = 1.2f, height = 0.05f, y = -0.22f;
        holdBack.localPosition = new Vector3(0f, y, 0.001f);
        holdBack.localScale = new Vector3(width, height, 1f);
        float w = width * Mathf.Clamp01(hold);
        holdBar.gameObject.SetActive(w > 0f);
        holdBar.localPosition = new Vector3((w - width) * 0.5f, y, 0f);
        holdBar.localScale = new Vector3(Mathf.Max(w, 0.0001f), height, 1f);
        holdBar.GetComponent<Renderer>().sharedMaterial = MaterialFor(color);
    }

    private TextMesh MakeText(string name, float scale)
    {
        var go = new GameObject(name);
        go.transform.SetParent(transform, false);
        var text = go.AddComponent<TextMesh>();
        Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        text.font = font;
        go.GetComponent<MeshRenderer>().sharedMaterial = font.material;
        text.fontSize = 60;
        text.characterSize = characterSize * scale;
        text.anchor = TextAnchor.MiddleCenter;
        text.alignment = TextAlignment.Center;
        return text;
    }

    private Transform MakeQuad(string name, Color color, Transform parent)
    {
        GameObject quad = GameObject.CreatePrimitive(PrimitiveType.Quad);
        Destroy(quad.GetComponent<Collider>());
        quad.name = name;
        quad.transform.SetParent(parent, false); // Quads and TextMesh both read from the -Z side.
        quad.GetComponent<Renderer>().sharedMaterial = MaterialFor(color);
        return quad.transform;
    }

    internal Material MaterialFor(Color color)
    {
        if (materials.TryGetValue(color, out Material m) && m != null) return m;
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null) shader = Shader.Find("Sprites/Default");
        m = new Material(shader) { name = "BoothGuide " + color };
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", color);
        m.color = color;
        materials[color] = m;
        return m;
    }

    private void OnDisable()
    {
        connection?.Dispose();
        connection = null;
        connectionStatus = "Stopped";
    }

    private void OnDestroy()
    {
        foreach (Material m in materials.Values)
            if (m != null) Destroy(m);
        materials.Clear();
    }

    // One stick figure: a line per matched limb plus a head sphere at the nose.
    private sealed class Figure
    {
        public readonly GameObject Root;
        private readonly PhotoBoothGuide owner;
        private readonly List<LineRenderer> lines = new List<LineRenderer>();
        private readonly Transform head;

        public Figure(Transform parent, PhotoBoothGuide owner)
        {
            this.owner = owner;
            Root = new GameObject("Figure");
            Root.transform.SetParent(parent, false);
            GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Destroy(sphere.GetComponent<Collider>());
            sphere.name = "Head";
            sphere.transform.SetParent(Root.transform, false);
            head = sphere.transform;
        }

        public void Set(BoothStatusFigure figure, Transform anchor, float offsetX, bool mirror, Func<int, Color> colorOf)
        {
            int count = figure.SegmentCount;
            // Stand on the anchor: the lowest point (an ankle) touches y = 0.
            float floor = float.PositiveInfinity;
            for (int s = 0; s < count; s++) floor = Mathf.Min(floor, figure.Start(s).y, figure.End(s).y);
            if (float.IsInfinity(floor)) floor = 0f;
            Vector3 ToWorld(Vector3 p) =>
                anchor.TransformPoint(new Vector3((mirror ? -p.x : p.x) + offsetX, p.y - floor, p.z));

            while (lines.Count < count)
            {
                var line = new GameObject($"Segment_{lines.Count}").AddComponent<LineRenderer>();
                line.transform.SetParent(Root.transform, false);
                line.useWorldSpace = true;
                line.positionCount = 2;
                line.numCapVertices = 4;
                lines.Add(line);
            }
            for (int s = 0; s < lines.Count; s++)
            {
                LineRenderer line = lines[s];
                line.gameObject.SetActive(s < count);
                if (s >= count) continue;
                line.startWidth = line.endWidth = owner.lineWidth;
                line.SetPosition(0, ToWorld(figure.Start(s)));
                line.SetPosition(1, ToWorld(figure.End(s)));
                line.sharedMaterial = owner.MaterialFor(colorOf(s));
            }

            bool hasHead = count > NeckSegment;
            head.gameObject.SetActive(hasHead);
            if (hasHead)
            {
                head.position = ToWorld(figure.End(NeckSegment));
                head.localScale = Vector3.one * owner.headSize;
                head.GetComponent<Renderer>().sharedMaterial = owner.MaterialFor(colorOf(NeckSegment));
            }
        }
    }
}
