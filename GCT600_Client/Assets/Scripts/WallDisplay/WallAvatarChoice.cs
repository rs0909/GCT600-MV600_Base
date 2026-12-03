using System;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Wall display: shows one participant (slot A or B) as the character they picked on their headset
// (QuestAvatarChoice publishes it on relay channel "pick-<slot>": {"slot", "avatar": "boy" | "girl"}).
// One candidate avatar per character, each set up like the slot's avatar (MixamoRetargeter + HybridAvatarRoot +
// WallSlotAvatar, i.e. body from the slot's pose port, standing at that Quest's head); only the picked one is
// active. Before a pick arrives the first candidate is shown.
public sealed class WallAvatarChoice : MonoBehaviour
{
    public string slot = "A";
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    [Tooltip("Relay channel prefix of the picks (+ slot). Not \"avatar-\": the Meta avatar streams use those.")]
    public string pickChannelPrefix = "pick-";

    [Serializable]
    public class Candidate
    {
        public string id = "boy";
        public GameObject avatar;
    }

    public Candidate[] candidates = Array.Empty<Candidate>();

    [Header("Read only")]
    public string status = "";
    [SerializeField] private string picked = "";

    [Serializable]
    private class AvatarMessage
    {
        public string slot;
        public string avatar;
    }

    private MetaAvatarRelayConnection connection;

    /// <summary>The avatar shown for this slot now (null before any is set up).</summary>
    public GameObject Current
    {
        get
        {
            int index = Array.FindIndex(candidates, c => c != null && c.id == picked);
            return index >= 0 ? candidates[index].avatar : null;
        }
    }

    private void Start()
    {
        Show(candidates.Length > 0 ? candidates[0].id : "");
        try { connection = new MetaAvatarRelayConnection(serverAddress, serverPort, pickChannelPrefix + slot, false); }
        catch (Exception ex) { Debug.LogError("[WallAvatarChoice] " + ex.Message, this); }
        status = $"slot {slot}: waiting for {pickChannelPrefix + slot}";
    }

    private void OnDestroy()
    {
        connection?.Dispose();
        connection = null;
    }

    private void Update()
    {
        while (connection != null && connection.TryTake(out byte[] packet))
        {
            try
            {
                var decoded = MetaAvatarNetworkProtocol.Decode(packet);
                var message = JsonUtility.FromJson<AvatarMessage>(Encoding.UTF8.GetString(decoded.AvatarData));
                if (message != null && !string.IsNullOrEmpty(message.avatar) && message.avatar != picked)
                    Show(message.avatar);
            }
            catch (Exception ex) { Debug.LogWarning("[WallAvatarChoice] Bad message: " + ex.Message, this); }
        }
    }

    private void Show(string id)
    {
        int index = Array.FindIndex(candidates, c => c != null && string.Equals(c.id, id, StringComparison.OrdinalIgnoreCase));
        if (index < 0) return;
        picked = candidates[index].id;
        for (int i = 0; i < candidates.Length; i++)
            if (candidates[i]?.avatar != null) candidates[i].avatar.SetActive(i == index);
        status = $"slot {slot}: showing {picked}";
        Debug.Log($"[WallAvatarChoice] {status}", this);
    }
}
