using System;
using System.Collections.Generic;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Shows photobooth shots (GCT600_Server/photobooth) as frozen poses.
// Subscribes to the relay result channel; each message is a shot of one or more people: a stick figure per
// person, and optionally a Humanoid model posed the same way. Messages with the same shot number share one
// photo: people are kept by slot, so per-person shots (rule "each") stand side by side. A refined result
// (EgoExoMoCap) either stands next to the preview (MediaPipe), offset by refinedOffset, or replaces it
// (refinedDisplay). A new session id clears all shots. The relay keeps only the newest message per subscriber,
// so a message can be skipped when two arrive within one frame.
[DisallowMultipleComponent]
public sealed class PhotoPoseReceiver : MonoBehaviour
{
    public enum Layout { Strip, InPlace }
    public enum RefinedDisplay { SideBySide, Replace }

    [Header("Relay")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    public string channel = "photo";

    [Header("Placement")]
    [Tooltip("Strip: each shot stands on stripAnchors[shot], centred on its people. InPlace: where the people stood.")]
    public Layout layout = Layout.Strip;
    public Transform[] stripAnchors = new Transform[4];
    [Tooltip("InPlace: maps the reference space into this scene, same as HeadPoseReceiver.displayOrigin.")]
    public Transform displayOrigin;
    [Tooltip("SideBySide: the refined (EgoExoMoCap) people stand next to the preview (MediaPipe) ones. " +
             "Replace: the refined result takes the preview's place.")]
    public RefinedDisplay refinedDisplay = RefinedDisplay.SideBySide;
    [Tooltip("Show only this participant's results (Quest slot \"A\" / \"B\"; QuestBoothPanels sets it on the headset). " +
             "With independent sessions both participants' shot N share a row otherwise. Empty: everyone (wall).")]
    public string onlySlot = "";
    [Tooltip("SideBySide: where the refined group stands relative to the preview group (anchor axes, metres).")]
    public Vector3 refinedOffset = new Vector3(1.0f, 0f, 0f);

    [Header("Look")]
    public bool showStickFigure = true;
    public float jointSize = 0.05f;
    public float boneWidth = 0.025f;
    [Tooltip("Optional Humanoid model (e.g. Assets/Avatars/Student.fbx) posed like each person.")]
    public GameObject humanoidPrefab;
    private readonly Dictionary<string, GameObject> slotHumanoids = new Dictionary<string, GameObject>();

    /// <summary>The character for one participant's figures ("A" / "B"), e.g. the one they picked
    /// (QuestAvatarChoice); null: back to humanoidPrefab. May be an inactive template. Applies to shots shown later.</summary>
    public void SetHumanoidForSlot(string slot, GameObject template)
    {
        if (string.IsNullOrEmpty(slot)) return;
        if (template == null) slotHumanoids.Remove(slot);
        else slotHumanoids[slot] = template;
    }
    public bool matchBodySize = true;
    public Color colorA = Color.green;
    public Color colorB = Color.yellow;
    public Color colorOther = Color.white;
    [Tooltip("SideBySide: colour of the refined (EgoExoMoCap) figures.")]
    public Color colorRefined = Color.cyan;

    [Header("Runtime status")]
    [SerializeField] private string connectionStatus;
    [SerializeField] private string session;
    [SerializeField] private int shotsShown;

    private MetaAvatarRelayConnection connection;
    private readonly Dictionary<int, ShotEntry> shots = new Dictionary<int, ShotEntry>();
    private readonly Dictionary<Color, Material> materials = new Dictionary<Color, Material>();
    private bool wasConnected;

    public event Action<PhotoPoseMessage> ShotShown;

    private void OnEnable()
    {
        wasConnected = false;
        // keepAll: every shot's preview and refined result must be shown, even when two arrive within one frame
        // (the refined result is followed at once by the re-chosen photo's preview) or while the app is paused.
        try { connection = new MetaAvatarRelayConnection(serverAddress, serverPort, channel, false, true); }
        catch (Exception ex)
        {
            Debug.LogError($"[PhotoPoseReceiver {channel}] " + ex.Message, this);
            enabled = false;
        }
    }

    private void Update()
    {
        connectionStatus = connection?.Status ?? "Stopped";
        bool connected = connection != null && connection.Connected;
        if (connected != wasConnected)
        {
            if (connected) Debug.Log($"[PhotoPoseReceiver {channel}] Connected to {serverAddress}:{serverPort}", this);
            else Debug.LogWarning($"[PhotoPoseReceiver {channel}] Disconnected ({connectionStatus}). Retrying.", this);
            wasConnected = connected;
        }
        for (int n = 0; n < 16 && connection != null && connection.TryTake(out byte[] packet); n++)
            Receive(packet);
    }

    private void Receive(byte[] packet)
    {
        try
        {
            var decoded = MetaAvatarNetworkProtocol.Decode(packet);
            var message = JsonUtility.FromJson<PhotoPoseMessage>(Encoding.UTF8.GetString(decoded.AvatarData));
            if (message == null) throw new FormatException("Empty JSON");
            Show(message);
        }
        catch (Exception ex)
        {
            Debug.LogWarning($"[PhotoPoseReceiver {channel}] Bad message: {ex.Message}", this);
        }
    }

    public void Show(PhotoPoseMessage message)
    {
        if (message.session != session)
        {
            Clear();
            session = message.session;
        }
        if (message.shot < 0) return;

        int rank = message.stage == "refined" ? 1 : 0;
        var incoming = new List<PhotoPosePerson>();
        foreach (PhotoPosePerson person in message.people ?? Array.Empty<PhotoPosePerson>())
            if (string.IsNullOrEmpty(onlySlot) || person.slot == onlySlot) incoming.Add(person);
        if (!string.IsNullOrEmpty(onlySlot) && incoming.Count == 0) return; // the other participant's shot
        if (!shots.TryGetValue(message.shot, out ShotEntry entry)) shots[message.shot] = entry = new ShotEntry();
        bool changed = entry.root == null;
        bool sideBySide = refinedDisplay == RefinedDisplay.SideBySide;
        foreach (PhotoPosePerson person in incoming)
        {
            string key = string.IsNullOrEmpty(person.slot) ? $"#{entry.people.Count}" : person.slot;
            if (sideBySide) key = rank + ":" + key; // preview and refined are kept apart
            if (entry.people.TryGetValue(key, out var existing) && existing.rank > rank)
                continue; // a late preview must not replace the refined result
            entry.people[key] = (person, rank);
            changed = true;
        }
        if (!changed) return;

        if (entry.root != null) Destroy(entry.root);
        GameObject root = new GameObject($"Shot_{message.shot + 1}");
        for (int stage = 0; stage <= 1; stage++)
        {
            // Side by side, each stage's group is centred on its own: the two estimates need not agree on where
            // the people stood (the preview may only guess the depth).
            var persons = new List<PhotoPosePerson>();
            foreach (var kept in entry.people.Values)
                if (!sideBySide || kept.rank == stage) persons.Add(kept.person);
            if (persons.Count == 0 || (!sideBySide && stage == 1)) continue;
            Vector3 offset = sideBySide && stage == 1 ? refinedOffset : Vector3.zero;
            Func<Vector3, Vector3> toWorld = Placement(message.shot, persons, root.transform, offset);
            foreach (PhotoPosePerson person in persons)
                BuildPerson(person, root.transform, toWorld, sideBySide && stage == 1);
        }
        entry.root = root;
        shotsShown = shots.Count;

        var slots = new List<string>();
        foreach (var p in message.people ?? Array.Empty<PhotoPosePerson>()) slots.Add($"{p.slot}({p.anchor})");
        Debug.Log($"[PhotoPoseReceiver] Shot {message.shot + 1}/{message.total} {message.stage} from {message.refiner}, " +
                  $"target {message.target}: {(slots.Count > 0 ? string.Join(", ", slots) : "nobody")}", this);
        ShotShown?.Invoke(message);
    }

    public void Clear()
    {
        foreach (var entry in shots.Values)
            if (entry.root != null) Destroy(entry.root);
        shots.Clear();
        shotsShown = 0;
    }

    // Parents the shot root and returns reference-space -> world (offset in the anchor's axes).
    private Func<Vector3, Vector3> Placement(int shot, List<PhotoPosePerson> persons, Transform root, Vector3 offset)
    {
        Transform anchor = stripAnchors != null && stripAnchors.Length > 0
            ? stripAnchors[shot % stripAnchors.Length] : null;
        if (layout == Layout.Strip && anchor != null)
        {
            root.SetParent(anchor, false);
            // Centre the group's hips on the anchor; heights stay as captured (reference y = 0 is the floor).
            Vector3 centre = GroupCentre(persons);
            centre.y = 0f;
            return p => anchor.TransformPoint(p - centre + offset);
        }
        root.SetParent(transform, false);
        if (layout == Layout.Strip)
            Debug.LogWarning("[PhotoPoseReceiver] Strip layout needs stripAnchors; showing the shot in place.", this);
        return p => displayOrigin != null ? displayOrigin.TransformPoint(p + offset) : p + offset;
    }

    private static Vector3 GroupCentre(List<PhotoPosePerson> persons)
    {
        Vector3 sum = Vector3.zero;
        int n = 0;
        foreach (var person in persons)
        {
            if (person.TryGet("left_hip", out Vector3 l) && person.TryGet("right_hip", out Vector3 r))
            {
                sum += (l + r) * 0.5f;
                n++;
            }
        }
        return n > 0 ? sum / n : Vector3.zero;
    }

    private void BuildPerson(PhotoPosePerson person, Transform shotRoot, Func<Vector3, Vector3> toWorld, bool refined)
    {
        int count = person.Count;
        if (count == 0) return;
        var world = new Vector3[count];
        for (int i = 0; i < count; i++) world[i] = toWorld(person.Position(i));

        GameObject go = new GameObject((refined ? "Refined_" : "Person_") + person.slot);
        go.transform.SetParent(shotRoot, false);
        Color color = refined ? colorRefined : person.slot == "A" ? colorA : person.slot == "B" ? colorB : colorOther;

        if (showStickFigure) BuildStickFigure(go.transform, person, world, color);

        GameObject source = humanoidPrefab;
        if (person.slot != null && slotHumanoids.TryGetValue(person.slot, out GameObject picked) && picked != null)
            source = picked; // the character this participant chose (QuestAvatarChoice)
        if (source != null)
        {
            GameObject model = Instantiate(source, go.transform);
            model.name = source.name;
            model.transform.rotation = shotRoot.rotation;
            // Only the pose is wanted: stop anything on the model that would move it.
            foreach (var behaviour in model.GetComponentsInChildren<MonoBehaviour>(true)) behaviour.enabled = false;
            if (!model.activeSelf) model.SetActive(true); // a template kept inactive (SetHumanoidForSlot)
            Animator animator = model.GetComponentInChildren<Animator>();
            bool posed = HumanoidPhotoPoser.Apply(animator, name =>
            {
                for (int i = 0; i < count; i++)
                    if (person.names[i] == name) return world[i];
                return null;
            }, matchBodySize);
            if (animator != null) animator.enabled = false;
            if (!posed)
            {
                Debug.LogWarning($"[PhotoPoseReceiver] Could not pose '{source.name}' for {person.slot}: " +
                                 "needs a Humanoid Animator and hip/shoulder joints.", this);
                Destroy(model);
            }
        }
    }

    private void BuildStickFigure(Transform parent, PhotoPosePerson person, Vector3[] world, Color color)
    {
        Material material = MaterialFor(color);
        var used = new HashSet<int>();
        int[] bones = person.bones ?? Array.Empty<int>();
        for (int b = 0; b + 1 < bones.Length; b += 2)
        {
            int i = bones[b], j = bones[b + 1];
            if (i < 0 || j < 0 || i >= world.Length || j >= world.Length) continue;
            used.Add(i);
            used.Add(j);
            var line = new GameObject($"Bone_{person.names[i]}-{person.names[j]}").AddComponent<LineRenderer>();
            line.transform.SetParent(parent, false);
            line.useWorldSpace = false;
            line.positionCount = 2;
            line.SetPosition(0, parent.InverseTransformPoint(world[i]));
            line.SetPosition(1, parent.InverseTransformPoint(world[j]));
            line.startWidth = line.endWidth = boneWidth;
            line.sharedMaterial = material;
        }
        // Joints without bones (e.g. fingers) are skipped to keep the figure readable.
        foreach (int i in used)
        {
            GameObject sphere = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Destroy(sphere.GetComponent<Collider>());
            sphere.name = person.names[i];
            sphere.transform.SetParent(parent, false);
            sphere.transform.position = world[i];
            sphere.transform.localScale = Vector3.one * jointSize;
            sphere.GetComponent<Renderer>().sharedMaterial = material;
        }
    }

    private Material MaterialFor(Color color)
    {
        if (materials.TryGetValue(color, out Material m) && m != null) return m;
        Shader shader = Shader.Find("Universal Render Pipeline/Unlit");
        if (shader == null) shader = Shader.Find("Sprites/Default");
        m = new Material(shader) { name = "PhotoPose " + color };
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", color);
        m.color = color;
        materials[color] = m;
        return m;
    }

    // One photo slot: the people shown in it, by slot, with the stage rank they came from.
    private sealed class ShotEntry
    {
        public GameObject root;
        public readonly Dictionary<string, (PhotoPosePerson person, int rank)> people =
            new Dictionary<string, (PhotoPosePerson person, int rank)>();
    }

    private void OnDisable()
    {
        connection?.Dispose();
        connection = null;
        connectionStatus = "Stopped";
    }

    private void OnDestroy()
    {
        Clear();
        foreach (Material m in materials.Values)
            if (m != null) Destroy(m);
        materials.Clear();
    }
}
