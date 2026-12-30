"""python main.py validate | train [timesteps] [seed] | train_ppo | results | train_classifier | whatif"""
import sys

cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
if cmd == "validate":
    from experiments.validation import main; main()
elif cmd == "train_ppo":
    from ppo.phase6 import main
    main(sys.argv[2:])
elif cmd == "train":
    from ppo.train_ppo import train
    train(int(sys.argv[2]) if len(sys.argv) > 2 else 100_000,
          int(sys.argv[3]) if len(sys.argv) > 3 else 0)
elif cmd == "train_classifier":
    from classifier.train_classifier import main
    main()
elif cmd == "whatif":
    from digital_twin.whatif import main
    main(sys.argv[2:])
elif cmd == "results":
    from experiments.generate_results import main; main()
else:
    print(__doc__)
