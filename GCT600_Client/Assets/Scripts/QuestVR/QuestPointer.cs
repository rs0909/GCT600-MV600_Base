using System;
using System.Collections.Generic;
using UnityEngine;

// Pointing for the Quest UIs (QuestAvatarChoice, QuestChoiceController): a ray from each held controller, or from
// each tracked hand when no controller is held. A click is the controller's index trigger or a thumb-index pinch
// (on the frame it starts). The UI tests the rays against its own layout and calls Draw with the hit, or Hide.
public sealed class QuestPointer
{
    public struct Pointer
    {
        public int index;   // 0, 1: left / right controller; 2..: hands
        public Ray ray;
        public bool click;
    }

    public float rayLength = 6f;
    public Color color = new Color(0.85f, 0.95f, 1f);

    /// <summary>Diagnostics after Poll: hand components found, hands tracked, the active controller.</summary>
    public int HandsFound => hands.Length;
    public int HandsTracked { get; private set; }
    public string Describe() =>
        $"hands found {hands.Length}, tracked {HandsTracked}, active input {OVRInput.GetActiveController()}, pointers {active.Count}";
    public Color hitColor = new Color(1f, 0.55f, 0.1f);

    private readonly OVRCameraRig rig;
    private readonly OVRHand[] hands;
    private readonly bool[] wasPinching;
    private readonly Transform lineParent;
    private readonly Material material;
    private readonly float width;
    private readonly List<LineRenderer> lines = new List<LineRenderer>();
    private readonly List<Pointer> active = new List<Pointer>();

    public QuestPointer(Transform lineParent, Material material, float width)
    {
        this.lineParent = lineParent;
        this.material = material;
        this.width = width;
        rig = UnityEngine.Object.FindFirstObjectByType<OVRCameraRig>();
        hands = UnityEngine.Object.FindObjectsByType<OVRHand>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        wasPinching = new bool[hands.Length];
    }

    /// <summary>This frame's pointers (controllers when held, otherwise tracked hands). Lines are not drawn yet.</summary>
    public List<Pointer> Poll()
    {
        active.Clear();
        // Controllers stay "connected" for a while after they are put down, so go by the input in use: the active
        // controller is the hands while hand tracking drives the hands, the Touch controllers while they are held.
        OVRInput.Controller inUse = OVRInput.GetActiveController();
        bool touchInUse = (inUse & OVRInput.Controller.Touch) != 0;
        bool handsInUse = (inUse & OVRInput.Controller.Hands) != 0 || !touchInUse;
        bool left = touchInUse && OVRInput.IsControllerConnected(OVRInput.Controller.LTouch);
        bool right = touchInUse && OVRInput.IsControllerConnected(OVRInput.Controller.RTouch);
        AddController(0, left, rig != null ? rig.leftControllerAnchor : null, OVRInput.Controller.LTouch);
        AddController(1, right, rig != null ? rig.rightControllerAnchor : null, OVRInput.Controller.RTouch);
        HandsTracked = 0;
        for (int i = 0; i < hands.Length; i++)
        {
            OVRHand hand = hands[i];
            bool tracked = hand != null && hand.isActiveAndEnabled && hand.IsTracked;
            if (tracked) HandsTracked++;
            bool usable = handsInUse && tracked && hand.IsPointerPoseValid && !hand.IsSystemGestureInProgress &&
                          hand.PointerPose != null;
            if (!usable)
            {
                wasPinching[i] = false;
                continue;
            }
            // A firm pinch counts even when the tracker's confidence is low (GetFingerIsPinching needs high).
            bool pinching = hand.GetFingerIsPinching(OVRHand.HandFinger.Index) ||
                            hand.GetFingerPinchStrength(OVRHand.HandFinger.Index) > 0.85f;
            // OVRHand's PointerPose holds the pose in tracking space; with no pointer-pose root it sits at the scene
            // root, so the rig's placement (QuestRoomAlignment turns and moves it) has to be applied here.
            Transform pose = hand.PointerPose;
            Transform space = pose.parent == null && rig != null ? rig.trackingSpace : null;
            Vector3 origin = space != null ? space.TransformPoint(pose.localPosition) : pose.position;
            Vector3 direction = space != null ? space.TransformDirection(pose.localRotation * Vector3.forward) : pose.forward;
            active.Add(new Pointer
            {
                index = 2 + i,
                ray = new Ray(origin, direction),
                click = pinching && !wasPinching[i],
            });
            wasPinching[i] = pinching;
        }
        foreach (var line in lines) if (line != null) line.enabled = false; // drawn again by Draw
        return active;
    }

    private void AddController(int index, bool connected, Transform anchor, OVRInput.Controller controller)
    {
        if (!connected || anchor == null) return;
        active.Add(new Pointer
        {
            index = index,
            ray = new Ray(anchor.position, anchor.forward),
            click = OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger, controller),
        });
    }

    /// <summary>Draws the pointer's ray up to the hit point (hit colour) or at full length.</summary>
    public void Draw(Pointer pointer, Vector3? hit)
    {
        LineRenderer line = Line(pointer.index);
        line.enabled = true;
        line.SetPosition(0, pointer.ray.origin);
        line.SetPosition(1, hit ?? pointer.ray.origin + pointer.ray.direction * rayLength);
        line.material.color = hit.HasValue ? hitColor : color;
    }

    public void Hide()
    {
        foreach (var line in lines) if (line != null) line.enabled = false;
    }

    /// <summary>Where the ray crosses the plane z = planeZ of `space` (in its local coordinates), if ahead of it.</summary>
    public bool HitPlane(Ray ray, Transform space, float planeZ, out Vector3 local)
    {
        local = Vector3.zero;
        Vector3 o = space.InverseTransformPoint(ray.origin), d = space.InverseTransformDirection(ray.direction);
        if (Mathf.Abs(d.z) < 1e-5f) return false;
        float t = (planeZ - o.z) / d.z;
        if (t < 0f) return false;
        local = o + d * t;
        return Vector3.Distance(space.TransformPoint(local), ray.origin) <= rayLength;
    }

    private LineRenderer Line(int index)
    {
        while (lines.Count <= index)
        {
            var go = new GameObject("PointerRay_" + lines.Count);
            go.transform.SetParent(lineParent, false);
            var line = go.AddComponent<LineRenderer>();
            line.useWorldSpace = true;
            line.positionCount = 2;
            line.startWidth = line.endWidth = width;
            line.material = new Material(material);
            line.enabled = false;
            lines.Add(line);
        }
        return lines[index];
    }
}
