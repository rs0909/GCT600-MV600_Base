using System;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;
using UnityEngine.InputSystem;

// Wall display: one key for the next visitors. N (in the Game view) or GCT600 > Wall > New Booth Session asks the
// photo booth app for a new session (relay channel "booth-control": {"command": "new_session", "id", "time"}),
// the same as N in the booth's own window: both participants start from the first pose, a new recording and
// souvenir session start, the result boards are cleared, and each headset opens its avatar picker again
// (QuestAvatarChoice sees the booth's session change). WallVirtualWebcam adds this component when it is missing.
public sealed class BoothSessionControl : MonoBehaviour
{
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    public string channel = "booth-control";
    public Key newSessionKey = Key.N;
    [Tooltip("The request is sent for this long (the relay only passes on what arrives while connected).")]
    public float sendSeconds = 1.5f;

    [Header("Read only")]
    public string status = "";

    [Serializable]
    private class ControlMessage
    {
        public int version = 1;
        public string command = "new_session";
        public string id;
        public double time;
        public string from = "wall";
    }

    private MetaAvatarRelayConnection connection;
    private ControlMessage pending;
    private float sendUntil, nextSend;
    private uint sequence;

    private void OnEnable()
    {
        try { connection = new MetaAvatarRelayConnection(serverAddress, serverPort, channel, true); }
        catch (Exception ex) { Debug.LogError("[BoothSessionControl] " + ex.Message, this); enabled = false; }
    }

    private void OnDisable()
    {
        connection?.Dispose();
        connection = null;
    }

    /// <summary>Ask the booth for a new session (next visitors).</summary>
    public void RequestNewSession()
    {
        pending = new ControlMessage
        {
            id = Guid.NewGuid().ToString("N"),
            time = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0,
        };
        sendUntil = Time.unscaledTime + sendSeconds;
        nextSend = 0f;
        status = "New session requested";
        Debug.Log("[BoothSessionControl] New booth session requested (next visitors).", this);
    }

    private void Update()
    {
        var keyboard = Keyboard.current;
        if (keyboard != null && keyboard[newSessionKey].wasPressedThisFrame) RequestNewSession();

        float now = Time.unscaledTime;
        if (pending == null || connection == null) return;
        if (now > sendUntil)
        {
            status = connection.Connected ? "Sent" : "Not sent: relay not connected (avatar_relay.py running?)";
            pending = null;
            return;
        }
        if (!connection.Connected || now < nextSend) return;
        nextSend = now + 0.25f; // a few times: the booth ignores repeats of the same id
        byte[] payload = Encoding.UTF8.GetBytes(JsonUtility.ToJson(pending));
        connection.Publish(MetaAvatarNetworkProtocol.Encode(sequence++, Time.realtimeSinceStartupAsDouble,
                                                           new float[7] { 0, 0, 0, 0, 0, 0, 1 }, payload));
    }
}
