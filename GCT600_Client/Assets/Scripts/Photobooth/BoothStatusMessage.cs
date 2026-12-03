using System;
using UnityEngine;

// JSON payload of the live booth status (GCT600_Server/photobooth/status.py). Field names match the JSON keys.
// segments: start/end points of the matched limbs, flat (segment, start|end, xyz), hip-centred metres in
// Unity axes (y up, x = camera image right, z = away from the camera).
[Serializable]
public class BoothStatusMessage
{
    public int version;
    public string session;
    public string state;      // "matching", "no-template", "cooldown", "done"
    public int shot;          // shots taken so far
    public int total;
    public string target;
    public string rule;       // "each" (one shot per person), "all" or "any"
    public string trigger;    // "peak" (best moment of a movement) or "hold" (hold the pose)
    public float threshold;
    public float score;
    public float hold;        // 0..1: hold progress, or for "peak" how close the current pass is to the threshold
    public float countdown;   // seconds before R saves a template, -1 when idle
    public BoothStatusFigure[] template;
    public BoothStatusPerson[] people;
    public BoothStatusSlot[] slots;   // independent sessions: every Quest slot's own progress (empty otherwise)
}

// Independent sessions (booth config "independent_sessions"): one participant's own target and shot count.
[Serializable]
public class BoothStatusSlot
{
    public string id;     // Quest slot "A" / "B" (or a camera id for someone without a Quest)
    public string target; // empty when done
    public int shot;      // shots taken so far
    public bool done;
    public BoothStatusFigure[] template;
}

[Serializable]
public class BoothStatusFigure
{
    public float[] segments;

    public int SegmentCount => segments == null ? 0 : segments.Length / 6;

    public Vector3 Start(int s) => Point(6 * s);
    public Vector3 End(int s) => Point(6 * s + 3);
    private Vector3 Point(int i) => new Vector3(segments[i], segments[i + 1], segments[i + 2]);
}

[Serializable]
public class BoothStatusPerson : BoothStatusFigure
{
    public string id;              // "P0" = left in the camera image, "P1" = right
    public float hold;             // 0..1 towards this person's shot
    public bool taken;             // already shot for this target (rule "each")
    public float score;            // -1 when not compared
    public bool ok;
    public float[] segment_scores; // cosine per segment, -2 when not compared
    public string slot;            // independent sessions: who this is ("A" / "B"), their target and shot
    public string target;
    public int shot;
}
