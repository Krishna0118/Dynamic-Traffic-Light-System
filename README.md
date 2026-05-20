# 🚦 AI-Powered Smart Traffic Signal Controller (Radisson Square)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![SUMO](https://img.shields.io/badge/Simulator-SUMO-yellow)
![PyTorch](https://img.shields.io/badge/ML-PyTorch-red)

## 📌 Project Overview
This project utilizes **Deep Reinforcement Learning (DQN)** to optimize traffic signal timings at the **Radisson Square** intersection in Indore.

Unlike traditional traffic lights that use fixed timers (static control), our AI agent observes the real-time traffic density and dynamically adjusts the green light duration to minimize congestion and reducing average waiting time.

The simulation is built on **SUMO (Simulation of Urban MObility)**, and the traffic logic is controlled via Python using the **TraCI** interface.

---

## 🚀 Key Features
* **Custom Map Integration:** A digitally recreated model of the Radisson Square intersection (`network3.net.xml`).
* **Dynamic Traffic Control:** The AI "sees" waiting cars and switches lights intelligently, rather than following a blind timer.
* **Deep Q-Network (DQN):** A neural network trained for 200 epochs to learn optimal traffic clearing strategies.
* **Realistic Traffic Modelling:** Custom demand flows simulating heavy peak-hour traffic (500 vehicles/hour per direction).
* **Emergency Vehicle Compliance:** Simulation physics includes emergency braking and safety gap enforcement.

---

## 🛠️ Technologies Used
* **Language:** Python
* **Simulator:** SUMO (Simulation of Urban MObility)
* **Interface:** TraCI (Traffic Control Interface)
* **Machine Learning:** PyTorch (Deep Q-Network implementation)
* **Map Design:** Netedit (SUMO Map Editor)

---

## 📂 Project Structure
```bash
├── maps/
│   ├── network3.net.xml        # The custom road network (Radisson Square)
│   ├── radisson_traffic.rou.xml # The heavy traffic demand file
│   └── tripinfo.xml            # Output statistics
├── models/
│   ├── radisson_final.bin      # Trained model (Demo version)
│   └── radisson_v2.bin         # Advanced trained model (200 epochs)
├── plots/                      # Training performance graphs
├── train.py                    # Main script for Training and Testing
├── configuration.sumocfg       # SUMO configuration linking map & traffic
└── requirements.txt            # Python dependencies

python train.py --train -e 200 -m indore_round_robin -s 500
python train.py -m indore_round_robin -s 500