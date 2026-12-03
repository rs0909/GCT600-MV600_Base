using System;
using System.IO;
using UnityEngine;

// Reads the photo booth's webcam calibration (GCT600_Server/photobooth/camera.json, written by
// `python -m photobooth.calibrate_pose`): where the webcam is in the Quest reference space.
public static class BoothCameraFile
{
    public const string DefaultPath = "../GCT600_Server/photobooth/camera.json";

    [Serializable]
    private sealed class Json
    {
        public float[] position;
        public float[] rotation;
        public bool pose_calibrated;
        public float pose_rms_px;
        public SlotsJson slots;
    }

    // "slots": {"B": {...}}: the webcam pose in another Quest's own tracking space (calibrate_pose --slot B).
    [Serializable]
    private sealed class SlotsJson
    {
        public SlotJson A;
        public SlotJson B;
    }

    [Serializable]
    private sealed class SlotJson
    {
        public float[] position;
        public float[] rotation;
        public float pose_rms_px;
        public string calibrated;
    }

    public struct Pose
    {
        public Vector3 position;     // webcam position, reference space
        public Quaternion rotation;  // webcam (Unity axes, +z = view direction) -> reference
        public float rmsPx;

        // The webcam's view direction on the floor plane (reference space); zero if it looks straight down.
        public Vector3 FlatForward => Vector3.ProjectOnPlane(rotation * Vector3.forward, Vector3.up);
    }

    // A relative path starts at the Unity project folder.
    public static string FullPath(string path) => Path.IsPathRooted(path)
        ? path
        : Path.GetFullPath(Path.Combine(Application.dataPath, "..", path));

    // True with the pose when the file exists and holds a calibrated pose; otherwise false and why.
    public static bool TryLoad(string path, out Pose pose, out string error)
    {
        pose = default;
        string full = FullPath(path);
        if (!File.Exists(full))
        {
            error = $"{full} not found; run photobooth.calibrate_pose.";
            return false;
        }
        Json data;
        try { data = JsonUtility.FromJson<Json>(File.ReadAllText(full)); }
        catch (Exception e)
        {
            error = $"{full}: {e.Message}";
            return false;
        }
        if (data == null || !data.pose_calibrated || data.position == null || data.position.Length != 3 ||
            data.rotation == null || data.rotation.Length != 4)
        {
            error = $"{full} has no calibrated pose; run photobooth.calibrate_pose.";
            return false;
        }
        pose.position = new Vector3(data.position[0], data.position[1], data.position[2]);
        pose.rotation = new Quaternion(data.rotation[0], data.rotation[1], data.rotation[2], data.rotation[3]);
        pose.rmsPx = data.pose_rms_px;
        error = null;
        return true;
    }

    // The webcam pose in `slot`'s own Quest tracking space ("slots" in camera.json), when that slot was calibrated
    // on its own (python -m photobooth.calibrate_pose --slot B). Slot A's own pose is the shared one (TryLoad).
    public static bool TryLoadSlot(string path, string slot, out Pose pose, out string calibrated)
    {
        pose = default;
        calibrated = null;
        string full = FullPath(path);
        if (!File.Exists(full)) return false;
        Json data;
        try { data = JsonUtility.FromJson<Json>(File.ReadAllText(full)); }
        catch (Exception) { return false; }
        SlotJson s = data?.slots == null ? null : slot == "A" ? data.slots.A : slot == "B" ? data.slots.B : null;
        if (s == null || s.position == null || s.position.Length != 3 || s.rotation == null || s.rotation.Length != 4)
            return false;
        pose.position = new Vector3(s.position[0], s.position[1], s.position[2]);
        pose.rotation = new Quaternion(s.rotation[0], s.rotation[1], s.rotation[2], s.rotation[3]);
        pose.rmsPx = s.pose_rms_px;
        calibrated = s.calibrated;
        return true;
    }
}
