using System;
using UnityEngine;

// JSON payload of a photobooth result (GCT600_Server/photobooth/refiners.py). Field names match the JSON keys.
// positions are x, y, z per joint in the reference space (Unity axes); bones are pairs of joint indices.
[Serializable]
public class PhotoPoseMessage
{
    public int version;
    public string session;
    public int shot;       // 0-based; -1 announces a new session
    public int total;
    public string stage;   // "session", "preview" or "refined"
    public string refiner;
    public string target;
    public double frame_time;
    public PhotoPosePerson[] people;
}

[Serializable]
public class PhotoPosePerson
{
    public string slot;    // "A"/"B" when matched to a Quest, otherwise "P0", "P1", ...
    public string anchor;
    public string[] names;
    public float[] positions;
    public int[] bones;

    public int Count => names == null || positions == null ? 0 : Mathf.Min(names.Length, positions.Length / 3);

    public Vector3 Position(int i) => new Vector3(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);

    public bool TryGet(string name, out Vector3 position)
    {
        int count = Count;
        for (int i = 0; i < count; i++)
        {
            if (names[i] == name)
            {
                position = Position(i);
                return true;
            }
        }
        position = default;
        return false;
    }
}
