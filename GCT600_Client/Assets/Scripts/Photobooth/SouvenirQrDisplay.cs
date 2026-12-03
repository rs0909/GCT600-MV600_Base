using System;
using System.Collections.Generic;
using System.Text;
using GCT600.AvatarNetworking;
using UnityEngine;

// Wall PC: shows each participant's souvenir QR code (relay channel "souvenir", from photobooth/souvenir.py) as a
// screen overlay, Quest A at the bottom left and Quest B at the bottom right, until a new session starts.
public sealed class SouvenirQrDisplay : MonoBehaviour
{
    [Header("Relay")]
    public string serverAddress = "127.0.0.1";
    public int serverPort = 5060;
    public string channel = "souvenir";

    [Header("Look")]
    [Tooltip("QR size as a share of the screen height.")]
    [Range(0.1f, 0.6f)] public float size = 0.28f;
    public string caption = "Scan for your photos";

    [Header("Read only")]
    [SerializeField] private string connectionStatus;
    [SerializeField] private string session;

    [Serializable]
    private class SouvenirMessage
    {
        public string session;
        public string slot;
        public string url;
        public string qr_png;
    }

    private MetaAvatarRelayConnection connection;
    private readonly Dictionary<string, Texture2D> codes = new Dictionary<string, Texture2D>();
    private GUIStyle style;

    private void OnEnable()
    {
        try { connection = new MetaAvatarRelayConnection(serverAddress, serverPort, channel, false); }
        catch (Exception ex) { Debug.LogError("[SouvenirQrDisplay] " + ex.Message, this); }
    }

    private void OnDisable()
    {
        connection?.Dispose();
        connection = null;
    }

    private void Update()
    {
        connectionStatus = connection?.Status ?? "Stopped";
        while (connection != null && connection.TryTake(out byte[] packet))
        {
            try
            {
                var decoded = MetaAvatarNetworkProtocol.Decode(packet);
                var message = JsonUtility.FromJson<SouvenirMessage>(Encoding.UTF8.GetString(decoded.AvatarData));
                if (message == null) continue;
                if (message.session != session) Clear(); // a new session (the booth announces it with no slot)
                session = message.session;
                if (string.IsNullOrEmpty(message.slot) || string.IsNullOrEmpty(message.qr_png)) continue;
                var texture = new Texture2D(2, 2, TextureFormat.RGB24, false) { filterMode = FilterMode.Point };
                texture.LoadImage(Convert.FromBase64String(message.qr_png));
                if (codes.TryGetValue(message.slot, out Texture2D old)) Destroy(old);
                codes[message.slot] = texture;
                Debug.Log($"[SouvenirQrDisplay] Souvenir {message.slot}: {message.url}", this);
            }
            catch (Exception ex)
            {
                Debug.LogWarning("[SouvenirQrDisplay] Bad message: " + ex.Message, this);
            }
        }
    }

    public void Clear()
    {
        foreach (var t in codes.Values) Destroy(t);
        codes.Clear();
    }

    private void OnGUI()
    {
        if (codes.Count == 0) return;
        if (style == null)
            style = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.UpperCenter, fontSize = 22,
                                                   normal = { textColor = Color.white } };
        float side = Screen.height * size;
        float margin = Screen.height * 0.03f;
        foreach (var pair in codes)
        {
            bool left = pair.Key != "B";
            float x = left ? margin : Screen.width - side - margin;
            float y = Screen.height - side - margin - 34f;
            GUI.DrawTexture(new Rect(x - 6, y - 6, side + 12, side + 12), Texture2D.whiteTexture);
            GUI.DrawTexture(new Rect(x, y, side, side), pair.Value, ScaleMode.ScaleToFit);
            GUI.Label(new Rect(x - 40, y + side + 8, side + 80, 30), $"Quest {pair.Key}  {caption}", style);
        }
    }
}
