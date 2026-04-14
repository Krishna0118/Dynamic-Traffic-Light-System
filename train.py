from __future__ import absolute_import
from __future__ import print_function

import os
import sys
import time
import optparse
import random
import serial
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt

# We need to import python modules from the $SUMO_HOME/tools directory
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

from sumolib import checkBinary  # noqa
import traci  # noqa

# --- CONFIGURATION ---
# The specific ID for Rasoma Square (Cluster)
RASOMA_ID = "cluster_2020642637_2020642641_2020642651_2023505448"
# ---------------------

# def get_vehicle_numbers(lanes):
#     vehicle_per_lane = dict()
#     for l in lanes:
#         vehicle_per_lane[l] = 0
#         # Check for vehicles in the last step
#         for k in traci.lane.getLastStepVehicleIDs(l):
#             if traci.vehicle.getLanePosition(k) > 10:
#                 vehicle_per_lane[l] += 1
#     return vehicle_per_lane

def get_google_maps_data(lanes):
    """
    Simulates fetching traffic data from the Google Maps API.
    Instead of counting cars (Camera), it calculates a 'Congestion Index' (0.0 to 1.0).
    
    Logic:
    - Google Maps Colors: Green (Fast), Orange (Slow), Red (Stopped).
    - We calculate: Congestion = 1.0 - (Current_Speed / Speed_Limit)
    """
    congestion_per_lane = dict()
    for l in lanes:
        # 1. Get the average speed of traffic in this lane (m/s)
        current_speed = traci.lane.getLastStepMeanSpeed(l)
        
        # 2. Get the max speed allowed on this lane (m/s)
        max_speed = traci.lane.getMaxSpeed(l)
        
        # 3. Check if lane is empty (No cars = No congestion)
        # SUMO returns 0 speed if there are no cars, but we must treat empty roads as "Green" (0 congestion)
        if traci.lane.getLastStepVehicleNumber(l) == 0:
            congestion = 0.0
        else:
            # Calculate Congestion Ratio
            # Example: Speed is 2m/s, Limit is 20m/s. Congestion = 1 - (2/20) = 0.9 (90% Jammed)
            congestion = 1.0 - (current_speed / max_speed)
            
            # Clamp value between 0.0 and 1.0 just in case
            congestion = max(0.0, min(1.0, congestion))
            
        congestion_per_lane[l] = round(congestion, 2)
        
    return congestion_per_lane

def get_waiting_time(lanes):
    waiting_time = 0
    for lane in lanes:
        waiting_time += traci.lane.getWaitingTime(lane)
    return waiting_time

def set_phase_duration(junction, phase_index, duration):
    """
    Sets the traffic light to a specific phase index instead of a state string.
    This is safer for complex junctions like clusters.
    """
    traci.trafficlight.setPhase(junction, phase_index)
    traci.trafficlight.setPhaseDuration(junction, duration)

class Model(nn.Module):
    def __init__(self, lr, input_dims, fc1_dims, fc2_dims, n_actions):
        super(Model, self).__init__()
        self.lr = lr
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions

        self.linear1 = nn.Linear(self.input_dims, self.fc1_dims)
        self.linear2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.linear3 = nn.Linear(self.fc2_dims, self.n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        self.loss = nn.MSELoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        actions = self.linear3(x)
        return actions

class Agent:
    def __init__(
        self,
        gamma,
        epsilon,
        lr,
        input_dims,
        fc1_dims,
        fc2_dims,
        batch_size,
        n_actions,
        junctions,
        max_memory_size=100000,
        epsilon_dec=5e-4,
        epsilon_end=0.05,
    ):
        self.gamma = gamma
        self.epsilon = epsilon
        self.lr = lr
        self.batch_size = batch_size
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions
        self.action_space = [i for i in range(n_actions)]
        self.junctions = junctions
        self.max_mem = max_memory_size
        self.epsilon_dec = epsilon_dec
        self.epsilon_end = epsilon_end
        self.mem_cntr = 0
        self.iter_cntr = 0
        self.replace_target = 100

        self.Q_eval = Model(
            self.lr, self.input_dims, self.fc1_dims, self.fc2_dims, self.n_actions
        )
        self.memory = dict()
        for junction in junctions:
            self.memory[junction] = {
                "state_memory": np.zeros(
                    (self.max_mem, self.input_dims), dtype=np.float32
                ),
                "new_state_memory": np.zeros(
                    (self.max_mem, self.input_dims), dtype=np.float32
                ),
                "reward_memory": np.zeros(self.max_mem, dtype=np.float32),
                "action_memory": np.zeros(self.max_mem, dtype=np.int32),
                "terminal_memory": np.zeros(self.max_mem, dtype=bool), # Changed np.bool to bool (numpy fix)
                "mem_cntr": 0,
                "iter_cntr": 0,
            }

    def store_transition(self, state, state_, action, reward, done, junction):
        index = self.memory[junction]["mem_cntr"] % self.max_mem
        self.memory[junction]["state_memory"][index] = state
        self.memory[junction]["new_state_memory"][index] = state_
        self.memory[junction]['reward_memory'][index] = reward
        self.memory[junction]['terminal_memory'][index] = done
        self.memory[junction]["action_memory"][index] = action
        self.memory[junction]["mem_cntr"] += 1

    def choose_action(self, observation):
        state = torch.tensor([observation], dtype=torch.float).to(self.Q_eval.device)
        if np.random.random() > self.epsilon:
            actions = self.Q_eval.forward(state)
            action = torch.argmax(actions).item()
        else:
            action = np.random.choice(self.action_space)
        return action
    
    def reset(self, junction_numbers):
        for junction_number in junction_numbers:
            self.memory[junction_number]['mem_cntr'] = 0

    def save(self, model_name):
        # Create models folder if it doesn't exist
        if not os.path.exists('models'):
            os.makedirs('models')
        torch.save(self.Q_eval.state_dict(), f'models/{model_name}.bin')

    def learn(self, junction):
        if self.memory[junction]['mem_cntr'] < self.batch_size:
            return

        self.Q_eval.optimizer.zero_grad()

        max_mem = min(self.memory[junction]['mem_cntr'], self.max_mem)
        batch = np.random.choice(max_mem, self.batch_size, replace=False)

        state_batch = torch.tensor(self.memory[junction]["state_memory"][batch]).to(
            self.Q_eval.device
        )
        new_state_batch = torch.tensor(
            self.memory[junction]["new_state_memory"][batch]
        ).to(self.Q_eval.device)
        reward_batch = torch.tensor(
            self.memory[junction]['reward_memory'][batch]).to(self.Q_eval.device)
        terminal_batch = torch.tensor(self.memory[junction]['terminal_memory'][batch]).to(self.Q_eval.device)
        action_batch = self.memory[junction]["action_memory"][batch]

        q_eval = self.Q_eval.forward(state_batch)[np.arange(self.batch_size), action_batch]
        q_next = self.Q_eval.forward(new_state_batch)
        q_next[terminal_batch] = 0.0
        q_target = reward_batch + self.gamma * torch.max(q_next, dim=1)[0]
        loss = self.Q_eval.loss(q_target, q_eval).to(self.Q_eval.device)

        loss.backward()
        self.Q_eval.optimizer.step()

        self.iter_cntr += 1
        self.epsilon = (
            self.epsilon - self.epsilon_dec
            if self.epsilon > self.epsilon_end
            else self.epsilon_end
        )

def run(train=True, model_name="model", epochs=50, steps=500, ard=False):
    if ard:
        arduino = serial.Serial(port='COM4', baudrate=9600, timeout=.1)
        def write_read(x):
            arduino.write(bytes(x, 'utf-8'))
            time.sleep(0.05)
            data = arduino.readline()
            return data

    epochs = epochs
    steps = steps
    best_time = np.inf
    total_time_list = list()

    # --- STEP 1: DYNAMIC SETUP ---
    # We start SUMO once briefly to read the map configuration (lanes & phases)
    # This prevents hardcoding errors.
    print("Checking network configuration...")
    traci.start(
        [checkBinary("sumo"), "-c", "configuration.sumocfg", "--tripinfo-output", "maps/tripinfo.xml"]
    )
    
    # 1. Verify ID
    all_junctions = traci.trafficlight.getIDList()
    target_junction = RASOMA_ID
    if target_junction not in all_junctions:
        print(f"WARNING: Your ID {target_junction} was not found. Available IDs: {all_junctions}")
        print("Using the first available traffic light instead.")
        target_junction = all_junctions[0]
    
    # 2. Get Input Dimensions (Number of Lanes)
    controlled_lanes = traci.trafficlight.getControlledLanes(target_junction)
    # FIX: Use set() to count only UNIQUE lanes (removes duplicates)
    actual_input_dims = len(set(controlled_lanes)) + 1
    print(f"Junction {target_junction} has {actual_input_dims} unique controlled lanes.")

    # 3. Get Action Space (Green Phases)
    logic = traci.trafficlight.getAllProgramLogics(target_junction)[0]
    green_phase_indices = []
    
    print("--- Detected Phases ---")
    for i, phase in enumerate(logic.phases):
        # Count how many lanes are actually moving (Green)
        # 'G' = Priority Green (Major), 'g' = Yield Green (Minor)
        green_lanes = phase.state.count('G') + phase.state.count('g')
        
        # SMART FILTER LOGIC:
        # We only want phases where at least 3 lanes are moving at once.
        # This ignores useless "single left turn" lights that block the main road.
        if green_lanes >= 1:
            print(f"Phase {i}: VALID (Moving {green_lanes} lanes)")
            green_phase_indices.append(i)
        else:
            print(f"Phase {i}: SKIPPED (Only {green_lanes} lanes moving - too small)")
            
    # num_actions = len(green_phase_indices)
    num_actions = 2 # 0 = keep, 1 = green
    # print(f"Total Actions: {num_actions} (Indices: {green_phase_indices})")
    print(f"Total Actions: {num_actions} (Round Robin Mode)")
    
    if num_actions == 0:
        sys.exit("Error: No green phases detected. Check your map in Netedit.")

    traci.close()
    # -----------------------------

    # Initialize Agent with dynamic dimensions
    brain = Agent(
        gamma=0.99,
        epsilon=0.0,
        lr=0.1,
        input_dims=actual_input_dims, # Dynamic input size
        fc1_dims=256,
        fc2_dims=256,
        batch_size=1024,
        n_actions=num_actions,        # Dynamic action size
        junctions=[0], # We only control one junction (index 0)
    )

    if not train:
        brain.Q_eval.load_state_dict(torch.load(f'models/{model_name}.bin', map_location=brain.Q_eval.device))

    print(f"Agent initialized on device: {brain.Q_eval.device}")

    # --- MAIN LOOP ---
    for e in range(epochs):
        if train:
            traci.start(
                [checkBinary("sumo"), "-c", "configuration.sumocfg", "--tripinfo-output", "tripinfo.xml"]
            )
        else:
            traci.start(
                [checkBinary("sumo-gui"), "-c", "configuration.sumocfg", "--tripinfo-output", "tripinfo.xml"]
            )

        print(f"epoch: {e}")
        step = 0
        total_time = 0
        min_duration = 5
        
        traffic_lights_time = {target_junction: 0}
        prev_wait_time = {target_junction: 0}
        prev_action = {0: 0} 
        
        # Initialize state with zeros based on dynamic size
        prev_vehicles_per_lane = {0: [0] * actual_input_dims}
        current_green_time = 0
        while step <= steps:
            traci.simulationStep()
            
            # We only control our specific target junction
            junction = target_junction
            junction_number = 0 # mapped to our list index

            # controlled_lanes was grabbed earlier, re-use it
            current_lanes = traci.trafficlight.getControlledLanes(junction)
            waiting_time = get_waiting_time(current_lanes)
            total_time += waiting_time
            
            if traffic_lights_time[junction] == 0:
                # NEW WAY (Google Maps API Approach):
                vehicles_per_lane = get_google_maps_data(current_lanes)
                
                # ==========================================
                # 1. FIND CURRENT PHASE
                # ==========================================
                current_sumo_phase = traci.trafficlight.getPhase(junction)
                if current_sumo_phase in green_phase_indices:
                    current_cycle_idx = green_phase_indices.index(current_sumo_phase)
                else:
                    current_cycle_idx = 0 # Default fallback
                # ==========================================

                # 2. CREATE STATE (Vehicles + Current Phase)
                reward = -1 * waiting_time
                state_ = list(vehicles_per_lane.values()) 
                state_.append(current_cycle_idx) # The AI now knows which lane is green!
                
                state = prev_vehicles_per_lane[junction_number]
                prev_vehicles_per_lane[junction_number] = state_
                
                # 3. STORE TRANSITION & CHOOSE ACTION
                brain.store_transition(state, state_, prev_action[junction_number], reward, (step==steps), junction_number)

                # Action is now 0 (Keep) or 1 (Switch)
                action_idx = brain.choose_action(state_)
                prev_action[junction_number] = action_idx
                
                # ==========================================
                # 4. APPLY ROUND-ROBIN LOGIC (WITH ANTI-STARVATION)
                # ==========================================
                # We force a switch if the AI tries to keep it green for more than 60 seconds
                if action_idx == 0 and current_green_time < 60:
                    # KEEP GREEN
                    next_cycle_idx = current_cycle_idx
                    sumo_phase_index = green_phase_indices[next_cycle_idx]
                    current_green_time += (min_duration + 10) # Add time to our tracker
                    
                else:
                    # SWITCH NEXT (or FORCED SWITCH)
                    # Show Yellow first!
                    yellow_phase_index = current_sumo_phase + 1 
                    traci.trafficlight.setPhase(junction, yellow_phase_index)
                    
                    # Let the simulation run for 4 seconds so cars can slow down safely
                    for _ in range(4):
                        traci.simulationStep()
                        step += 1
                        
                    # Move to the NEXT Green phase
                    next_cycle_idx = (current_cycle_idx + 1) % len(green_phase_indices)
                    sumo_phase_index = green_phase_indices[next_cycle_idx]
                    current_green_time = 0 # Reset tracker for the new lane
                # ==========================================
                
                # Set the final green phase directly
                set_phase_duration(junction, sumo_phase_index, min_duration + 10)

                # Arduino hardware output
                if ard:
                    ph = str(traci.trafficlight.getPhase(junction))
                    value = write_read(ph)

                # Reset timer
                traffic_lights_time[junction] = min_duration + 10
                
                # Train the brain
                if train:
                    brain.learn(junction_number)
            else:
                traffic_lights_time[junction] -= 1
            
            step += 1
        
        print("total_time", total_time)
        total_time_list.append(total_time)

        if total_time < best_time:
            best_time = total_time
            if train:
                brain.save(model_name)

        traci.close()
        sys.stdout.flush()
        if not train:
            break
            
    if train:
        # Create plots folder if it doesn't exist
        if not os.path.exists('plots'):
            os.makedirs('plots')
        plt.plot(list(range(len(total_time_list))), total_time_list)
        plt.xlabel("epochs")
        plt.ylabel("total time")
        plt.savefig(f'plots/time_vs_epoch_{model_name}.png')
        plt.show()

def get_options():
    optParser = optparse.OptionParser()
    optParser.add_option(
        "-m",
        dest='model_name',
        type='string',
        default="model",
        help="name of model",
    )
    optParser.add_option(
        "--train",
        action='store_true',
        default=False,
        help="training or testing",
    )
    optParser.add_option(
        "-e",
        dest='epochs',
        type='int',
        default=50,
        help="Number of epochs",
    )
    optParser.add_option(
        "-s",
        dest='steps',
        type='int',
        default=500,
        help="Number of steps",
    )
    optParser.add_option(
       "--ard",
        action='store_true',
        default=False,
        help="Connect Arduino", 
    )
    options, args = optParser.parse_args()
    return options

if __name__ == "__main__":
    options = get_options()
    model_name = options.model_name
    train = options.train
    epochs = options.epochs
    steps = options.steps
    ard = options.ard
    run(train=train, model_name=model_name, epochs=epochs, steps=steps, ard=ard)