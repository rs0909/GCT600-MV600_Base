using UnityEngine;

// Shows a renderer's texture mirrored left-right (texture scale -1, offset 1), e.g. the webcam video on the Quest's
// VR wall (QuadDisplay replaces the texture, not the material, so this keeps applying).
[RequireComponent(typeof(Renderer))]
public sealed class MirrorTexture : MonoBehaviour
{
    public bool mirror = true;
    private Renderer target;

    void Awake() => target = GetComponent<Renderer>();

    void LateUpdate()
    {
        Material m = target.material; // the same instance QuadDisplay uses
        m.mainTextureScale = new Vector2(mirror ? -1f : 1f, 1f);
        m.mainTextureOffset = new Vector2(mirror ? 1f : 0f, 0f);
    }
}
