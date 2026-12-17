"""Presenter notes for the results and conclusion slides, written by the team.
Keyed by the start of the slide title; build.py puts them in place of the notes in slides.py."""

NOTES = {
    "Results I:": """Speaker: Person 3. About 1 minute.

Moving on to the experimental results, we compared different training methods using a common target accuracy of 97.61%, which is 99% of the best single-process accuracy.

PyTorch DDP and MPI data parallelism took 197 and 350 milliseconds per step, respectively, because they exchanged the entire 67 MB gradient after every step. Due to limited cluster time, these experiments were stopped before reaching the target.

Local SGD reached the target in 152 seconds, while our 2D grid reduced it to 67 seconds. With adaptive averaging, we further reduced it to 27 seconds, achieving a 5.6-times speedup over local SGD.

All methods that reached the target maintained comparable test accuracy of around 97.4 to 97.5 percent.""",

    "Results II:": """Speaker: Person 3. About 1 minute.

In this experiment, we kept the number of machines and processes fixed at eight and sixteen, respectively, and changed only the grid shape.

The 16-by-1 configuration represents pure sample splitting. It took 247 seconds, with 86 percent of its time spent on communication.

The 1-by-16 configuration represents pure feature splitting and reached the target in just 19 seconds, achieving a 13-times speedup.

This improvement occurs because feature splitting communicates only a 128 KB partial output instead of exchanging large model weights.

This demonstrates that feature splitting is particularly effective for wide and sparse datasets like ours.""",

    "Results III:": """Speaker: Person 3. About 1 minute.

Next, we evaluated how frequently machines should average their model weights.

With a fixed tau of 8, the system performed 425 averaging rounds, transferred 14.4 GB of data and took approximately 90 seconds.

Our adaptive method required only 19 averaging rounds, transferred 0.64 GB and reached the same target in 27 seconds.

This represents approximately 22 times fewer averaging rounds and a 95.6 percent reduction in communication volume.

We also observed that setting the drift threshold too low caused unnecessary averaging, increasing training time.

Therefore, reducing unnecessary synchronization improves training speed while maintaining comparable accuracy.""",

    "Results IV:": """Speaker: Person 3. About 1 minute.

This slide demonstrates how our adaptive averaging mechanism behaves during training.

Initially, the weights change rapidly, so averaging occurs more frequently, with intervals ranging from 28 to 116 steps.

As the weights stabilize, the interval increases to the maximum limit of 256 steps.

This decision is made by measuring weight drift every four steps using an 8-byte communication check.

Our method took 27 seconds, which is close to the best fixed tau of 256, which took 26.2 seconds.

The advantage is that our method dynamically determines the averaging interval instead of manually selecting a fixed value.""",

    "Results V:": """Speaker: Person 3. About 1 minute.

To evaluate scalability, we increased the number of machines from one to eight using feature splitting, with one MPI process per machine to avoid competition for physical CPU resources.

The training time reduced from 17.5 seconds to 12.1 seconds, achieving a 1.45-times speedup.

Keeping the feature team within the same machine also resulted in a 12 percent performance improvement.

However, our AWS instances experienced network throttling after exhausting their burst allowance, reducing bandwidth to 0.39 gigabits per second.

This limitation further highlights the importance of reducing communication in distributed cloud environments.""",

    "Conclusion and Future Work": """Speaker: Person 3. About 1 minute. Then start the demo.

To conclude, we successfully extended the HybridSGD base paper's 2D parallel approach to neural networks running on cloud CPUs.

We achieved a 13-times speedup through feature splitting and 22 times fewer averaging rounds through adaptive averaging, while maintaining comparable test accuracy.

For future work, we aim to use machines with more physical cores, stable network bandwidth, larger feature dimensions and multiple random seeds.

We also plan to explore GPU implementations, Docker, Kubernetes and a 3D process grid that additionally splits hidden neurons.

Overall, our project demonstrates that efficient workload partitioning and adaptive synchronization can improve distributed neural network training.""",
}


def apply(prs):
    """Replace the notes of every slide whose title starts with a key of NOTES."""
    done = []
    for slide in prs.slides:
        t = next((sh.text_frame.text for sh in slide.shapes if sh.name == "Title"), "")
        for key, text in NOTES.items():
            if t.startswith(key):
                slide.notes_slide.notes_text_frame.text = text
                done.append(key)
    missing = set(NOTES) - set(done)
    assert not missing, f"no slide for notes: {missing}"
