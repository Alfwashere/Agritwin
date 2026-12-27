# AgriTwin_DigitalTwin
    pip install -r requirements.txt
    python main.py validate        # scenario tests + replay of the 160 recorded transitions
    python main.py train 100000 0  # PPO, seed 0 (repeat for seeds 1..4)
    python main.py results         # tables + figures in results/ (adds PPO if trained)

Parameters are inferred from the sample workbook, not from agronomic references.
PPO code (ppo/train_ppo.py) was written but NOT executed in the authoring sandbox.
