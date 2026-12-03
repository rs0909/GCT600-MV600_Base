using System;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

// Gives the AvatarQuest StreamManager a pose client that reaches the PC from the headset and comes back after drops.
// - Connects to the photo booth's fan-out port (photobooth/pose_fanout.py, 5055): 5050 serves one client, the wall.
// - Uses the relay PC's address (HeadPoseSender's, after TaekwonQuestSlot applied relay.txt).
// - StreamClient connects once in Start, blocks while connecting and never retries. So StreamManager's wall1 is
//   taken over here: the client is created with autoConnect off, a background probe checks the port answers,
//   and only then Connect runs; when the stream stays silent it reconnects the same way.
// MixamoRetargeter finds the client in StreamManager.activeClients as before.
[DefaultExecutionOrder(-50)]
[DisallowMultipleComponent]
public sealed class QuestPoseStream : MonoBehaviour
{
    public StreamManager streamManager;
    [Tooltip("Address source; read after TaekwonQuestSlot applies relay.txt. Empty: StreamManager wall1.ipAddress.")]
    public HeadPoseSender addressFrom;
    public int posePort = 5055;
    [Tooltip("Read this headset's own wearer from the booth's per-slot port (config \"pose_slot_ports\") instead of " +
             "posePort's pose 0, which is whoever stands left-most. Needs questSlot.")]
    public bool useSlotPort = false;
    public TaekwonQuestSlot questSlot;
    public int slotPortA = 5056;
    public int slotPortB = 5057;
    [Tooltip("Show the webcam video (port 5000 snapshots) on wall1's quad, as StreamManager does.")]
    public bool showWebcamOnWall = true;
    public float reconnectAfterSeconds = 3f;
    public float probeTimeoutSeconds = 1f;
    [Tooltip("Draw StreamClient's landmark spheres in front of the wall. Off in first-person VR: the Mixamo body " +
             "already shows the pose, and the spheres float in the room.")]
    public bool showLandmarkSpheres = false;

    [Header("Read only")]
    public string status = "";

    private const int Idle = 0, Probing = 1, Reachable = 2, Unreachable = 3;
    private int probeState = Idle;
    private Transform quad;
    private StreamClient client;
    private string host;
    private PoseData lastPose;
    private float lastDataTime = float.NegativeInfinity;
    private float nextProbe;

    private int landmarksChecked;

    // StreamClient spawns its landmark spheres as children of the client and only toggles their GameObjects,
    // so turning their renderers off keeps them hidden. Checked again only when new ones appear.
    private void HideLandmarkSpheres()
    {
        if (showLandmarkSpheres) return;
        int count = client.transform.childCount;
        if (count == landmarksChecked) return;
        foreach (var r in client.GetComponentsInChildren<Renderer>(true)) r.enabled = false;
        landmarksChecked = count;
    }

    void Awake()
    {
        if (streamManager == null) streamManager = GetComponent<StreamManager>();
        if (streamManager == null || streamManager.wall1 == null)
        {
            Debug.LogError("[QuestPoseStream] Needs a StreamManager.", this);
            enabled = false;
            return;
        }
        var wall = streamManager.wall1;
        host = addressFrom != null && !string.IsNullOrWhiteSpace(addressFrom.serverAddress)
            ? addressFrom.serverAddress.Trim() : wall.ipAddress;
        quad = wall.quadTransform;
        wall.quadTransform = null; // StreamManager.Start skips wall1; its client is made here instead.
    }

    void Start()
    {
        var wall = streamManager.wall1;
        if (useSlotPort && questSlot != null) // ActiveSlot is read from slot.txt in TaekwonQuestSlot.Awake
            posePort = questSlot.ActiveSlot == TaekwonQuestSlot.Slot.A ? slotPortA : slotPortB;
        if (quad != null && showWebcamOnWall)
        {
            var display = quad.GetComponent<QuadDisplay>();
            if (display == null) display = quad.gameObject.AddComponent<QuadDisplay>();
            display.snapshotUrl = $"http://{host}:{wall.poseWebPort}/snapshot";
        }

        var go = new GameObject($"{wall.name}_Pose_Client");
        go.transform.SetParent(streamManager.transform, false);
        client = go.AddComponent<StreamClient>();
        client.autoConnect = false; // Before its Start runs.
        client.ipAddress = host;
        client.port = posePort;
        client.clientType = StreamClient.ClientType.Pose;
        client.landmarkPrefab = streamManager.landmarkPrefab;
        client.visualizationRoot = quad != null ? quad : streamManager.transform;
        client.landmarkScale = streamManager.globalLandmarkScale;
        client.depthMultiplier = streamManager.globalDepthMultiplier;
        client.usePseudoDepth = streamManager.globalUsePseudoDepth;
        client.depthScale = streamManager.globalDepthScale;
        client.positionOffset = streamManager.globalPositionOffset;
        client.invertDepth = streamManager.globalInvertDepth;
        streamManager.activeClients.Add(client);
        status = $"waiting for {host}:{posePort}";
    }

    void Update()
    {
        if (client == null) return;
        HideLandmarkSpheres();
        float now = Time.unscaledTime;
        PoseData pose = client.latestPoseData;
        if (pose != null && !ReferenceEquals(pose, lastPose))
        {
            lastPose = pose;
            lastDataTime = now;
            status = $"receiving from {host}:{posePort}";
        }

        int state = Volatile.Read(ref probeState);
        if (state == Reachable)
        {
            client.Disconnect();
            client.Connect();
            lastDataTime = now; // Give the new connection time before judging it silent.
            nextProbe = now + reconnectAfterSeconds;
            status = $"connected to {host}:{posePort}";
            Volatile.Write(ref probeState, Idle);
        }
        else if (state == Unreachable)
        {
            status = $"{host}:{posePort} not answering (photo booth app running? adb reverse / firewall?)";
            nextProbe = now + reconnectAfterSeconds;
            Volatile.Write(ref probeState, Idle);
        }
        else if (state == Idle && now >= nextProbe && now - lastDataTime > reconnectAfterSeconds)
        {
            Volatile.Write(ref probeState, Probing);
            string h = host;
            int p = posePort;
            int timeoutMs = Mathf.RoundToInt(probeTimeoutSeconds * 1000f);
            new Thread(() => Volatile.Write(ref probeState, Probe(h, p, timeoutMs) ? Reachable : Unreachable))
                { IsBackground = true, Name = "pose-probe" }.Start();
        }
    }

    static bool Probe(string host, int port, int timeoutMs)
    {
        try
        {
            using (var tcp = new TcpClient())
            {
                IAsyncResult ar = tcp.BeginConnect(host, port, null, null);
                if (!ar.AsyncWaitHandle.WaitOne(timeoutMs)) return false;
                tcp.EndConnect(ar);
                return tcp.Connected;
            }
        }
        catch (Exception)
        {
            return false;
        }
    }
}
