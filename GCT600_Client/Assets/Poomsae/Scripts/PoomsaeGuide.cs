using UnityEngine;

// Runs the four shots in order for testing the ghost on its own, before the session flow exists: shows each
// pose on the ghost and the wall card, and moves on when the player matches it (or on a key press).
// In the booth the wall PC decides when a shot is taken (both visitors matched) and will drive
// InstructorGhost.ShowPose through the session channel instead.
public sealed class PoomsaeGuide : MonoBehaviour
{
    public InstructorGhost ghost;
    public PoseCardDisplay card;

    [Header("Testing")]
    public bool startOnPlay = true;
    [Tooltip("Move to the next pose by itself once the player matches the current one.")]
    public bool autoAdvance = true;
    [Range(0f, 1f)] public float matchScore = 0.8f;
    [Tooltip("How long the match must hold (Hold poses), in seconds.")]
    public float matchSeconds = 0.6f;
    [Tooltip("Pause after a match before the next pose, in seconds.")]
    public float afterMatch = 1.5f;
    [Tooltip("Next pose: this key, or B on the right controller.")]
    public UnityEngine.InputSystem.Key nextKey = UnityEngine.InputSystem.Key.N;

    private float held, cooldown = -1f;

    private void Start()
    {
        if (startOnPlay) Show(0);
    }

    public void Show(int i)
    {
        if (ghost == null || ghost.sequence == null) return;
        int count = ghost.sequence.poses.Count;
        if (count == 0) return;
        i = ((i % count) + count) % count;
        ghost.ShowPose(i);
        if (card != null) card.Show(ghost.sequence.poses[i], i, count);
        held = 0f;
        cooldown = -1f;
    }

    private void Update()
    {
        if (ghost == null || ghost.Pose == null) return;
        var kb = UnityEngine.InputSystem.Keyboard.current;
        bool next = (kb != null && kb[nextKey].wasPressedThisFrame) || OVRInput.GetDown(OVRInput.Button.Two);
        if (cooldown >= 0f)
        {
            cooldown -= Time.deltaTime;
            if (cooldown < 0f) next = true;
        }
        else if (autoAdvance)
        {
            bool peak = ghost.Pose.mode == PoomsaeSequence.Mode.Peak;
            float score = peak ? ghost.RecentBest : ghost.Score;
            held = score >= matchScore && (peak || ghost.AtPose) ? held + Time.deltaTime : 0f;
            if (held >= (peak ? 0f : matchSeconds) && score >= matchScore)
            {
                if (card != null) card.Matched();
                cooldown = afterMatch;
            }
        }
        if (next) Show(ghost.Current + 1);
    }
}
