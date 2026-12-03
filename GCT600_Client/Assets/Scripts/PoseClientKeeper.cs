using System;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

// A pose StreamClient that connects only once its port answers and reconnects when the stream goes silent.
// StreamClient connects once in Start, blocks while connecting and never retries, so the client is made with
// autoConnect off and a background TCP probe decides when Connect runs (as QuestPoseStream does for wall1).
// Its landmark spheres are hidden: the Mixamo body shows the pose. Call Tick every frame.
public sealed class PoseClientKeeper
{
    public readonly StreamClient Client;
    public readonly string Host;
    public readonly int Port;
    public float reconnectAfterSeconds = 3f;
    public float probeTimeoutSeconds = 1f;

    private const int Idle = 0, Probing = 1, Reachable = 2, Unreachable = 3;
    private int probeState = Idle;
    private PoseData lastPose;
    private float lastDataTime = float.NegativeInfinity;  // reset on reconnect, to give the connection time
    private float lastPoseTime = float.NegativeInfinity;  // only new poses
    private float nextProbe;
    private int landmarksChecked = -1;

    public PoseClientKeeper(Transform parent, string name, string host, int port, StreamManager settings = null)
    {
        Host = host;
        Port = port;
        var go = new GameObject(name);
        go.transform.SetParent(parent, false);
        var hidden = new GameObject("Landmarks (hidden)").transform;
        hidden.SetParent(go.transform, false);
        Client = go.AddComponent<StreamClient>();
        Client.autoConnect = false; // before its Start runs
        Client.ipAddress = host;
        Client.port = port;
        Client.clientType = StreamClient.ClientType.Pose;
        Client.visualizationRoot = hidden;
        if (settings != null)
        {
            Client.landmarkPrefab = settings.landmarkPrefab;
            Client.landmarkScale = settings.globalLandmarkScale;
        }
    }

    // True while new poses keep arriving.
    public bool PoseLive(float now, float staleSeconds) => now - lastPoseTime <= staleSeconds;

    public string Status => PoseLive(Time.unscaledTime, 1f) ? $"receiving {Host}:{Port}" : $"waiting for {Host}:{Port}";

    public void Tick(float now)
    {
        if (Client == null) return;
        HideLandmarks();
        PoseData pose = Client.latestPoseData;
        if (pose != null && !ReferenceEquals(pose, lastPose))
        {
            lastPose = pose;
            lastDataTime = lastPoseTime = now;
        }
        int state = Volatile.Read(ref probeState);
        if (state == Reachable)
        {
            Client.Disconnect();
            Client.Connect();
            lastDataTime = now;
            nextProbe = now + reconnectAfterSeconds;
            Volatile.Write(ref probeState, Idle);
        }
        else if (state == Unreachable)
        {
            nextProbe = now + reconnectAfterSeconds;
            Volatile.Write(ref probeState, Idle);
        }
        else if (state == Idle && now >= nextProbe && now - lastDataTime > reconnectAfterSeconds)
        {
            Volatile.Write(ref probeState, Probing);
            string h = Host;
            int p = Port;
            int timeoutMs = Mathf.RoundToInt(probeTimeoutSeconds * 1000f);
            new Thread(() => Volatile.Write(ref probeState, Probe(h, p, timeoutMs) ? Reachable : Unreachable))
                { IsBackground = true, Name = "pose-probe-" + p }.Start();
        }
    }

    private void HideLandmarks()
    {
        int count = Client.transform.childCount + Client.visualizationRoot.childCount;
        if (count == landmarksChecked) return;
        foreach (var r in Client.GetComponentsInChildren<Renderer>(true)) r.enabled = false;
        landmarksChecked = count;
    }

    private static bool Probe(string host, int port, int timeoutMs)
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
