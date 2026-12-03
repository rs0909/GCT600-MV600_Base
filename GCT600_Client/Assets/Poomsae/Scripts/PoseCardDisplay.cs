using UnityEngine;

// The pose card on the dojang's digital wall: the front view of the current pose (mirrored, so the visitor
// copies it like a mirror image), its name and the shot count.
public sealed class PoseCardDisplay : MonoBehaviour
{
    [Tooltip("Quad (or any renderer) that shows the card image.")]
    public Renderer cardRenderer;
    [Tooltip("Optional caption, e.g. '2 / 4  앞차기 (front kick)'.")]
    public TMPro.TMP_Text caption;
    [Tooltip("Optional frame tinted green when the pose is matched.")]
    public Renderer frame;
    public Color frameIdle = new Color(1f, 1f, 1f, 0.6f);
    public Color frameMatched = new Color(0.3f, 1f, 0.5f, 1f);

    private MaterialPropertyBlock block;

    public void Show(PoomsaeSequence.KeyPose pose, int index, int count)
    {
        block ??= new MaterialPropertyBlock();
        if (cardRenderer != null && pose.card != null)
        {
            cardRenderer.GetPropertyBlock(block);
            block.SetTexture("_BaseMap", pose.card);
            block.SetTexture("_MainTex", pose.card);
            cardRenderer.SetPropertyBlock(block);
        }
        if (caption != null) caption.text = $"{index + 1} / {count}   {pose.label}";
        SetFrame(frameIdle);
    }

    public void Matched() => SetFrame(frameMatched);

    private void SetFrame(Color c)
    {
        if (frame == null) return;
        block ??= new MaterialPropertyBlock();
        frame.GetPropertyBlock(block);
        block.SetColor("_BaseColor", c);
        frame.SetPropertyBlock(block);
    }
}
