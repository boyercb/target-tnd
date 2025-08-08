import random 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression

def generate_random_graph(num_nodes, edges_per_node):
    """Generates a random graph with a specified number of nodes and expected edges."""
    probability = edges_per_node / (num_nodes - 1)
    G = nx.erdos_renyi_graph(num_nodes, probability)
    return G

def assign_initial_states(G, infection_prob, recovery_prob, testing_prob, vaccine_prob, vaccine_efficacy):
    """Assigns initial states to nodes in the graph."""
    for node in G.nodes():
        G.nodes[node]['S1'] = True  # Susceptible to test negative pathogen
        G.nodes[node]['S2'] = True  # Susceptible to test positive pathogen
        G.nodes[node]['I1'] = False  # Infectious test negative pathogen
        G.nodes[node]['I2'] = False  # Infectious test positive pathogen
        G.nodes[node]['R1'] = False  # Recovered from test negative pathogen
        G.nodes[node]['R2'] = False  # Recovered from test positive pathogen
        G.nodes[node]['T1'] = False  # Tested for test negative pathogen
        G.nodes[node]['T2'] = False  # Tested for test positive pathogen
        G.nodes[node]['U'] = random.random() # Unmeasured confounder
        G.nodes[node]['X'] = random.random() # Measured confounder
        G.nodes[node]['time1'] = 0  # Event time for test negative pathogen
        G.nodes[node]['time2'] = 0  # Event time for test positive pathogen
        G.nodes[node]['vaccinated'] = False  # Not vaccinated initially
        G.nodes[node]['vaccine_prob'] = vaccine_prob # Probability of being vaccinated
        G.nodes[node]['infection_prob_1'] = infection_prob[0] # Infection probability for test negative pathogen
        G.nodes[node]['infection_prob_2'] = infection_prob[1] # Infection probability for test positive pathogen
        G.nodes[node]['recovery_prob_1'] = recovery_prob[0] # Probability of recovery for test negative pathogen
        G.nodes[node]['recovery_prob_2'] = recovery_prob[1] # Probability of recovery for test positive pathogen
        G.nodes[node]['testing_prob_1'] = testing_prob[0] # Probability of testing for test negative pathogen
        G.nodes[node]['testing_prob_2'] = testing_prob[1] # Probability of testing for test positive pathogen
        G.nodes[node]['vaccine_efficacy_1'] = vaccine_efficacy[0] # Efficacy of vaccine for test negative pathogen
        G.nodes[node]['vaccine_efficacy_2'] = vaccine_efficacy[1] # Efficacy of vaccine for test positive pathogen
        
        # Calculate individual vaccine probabilities based on confounders
        G.nodes[node]['vaccine_prob'] *= np.exp(G.nodes[node]['U'] + G.nodes[node]['X'] - 1)
        
        # Calculate individual infection probabilities based on confounders
        G.nodes[node]['infection_prob_1'] *= np.exp(G.nodes[node]['X'] - 0.5) 
        G.nodes[node]['infection_prob_2'] *= np.exp(G.nodes[node]['X'] - 0.5) 
        G.nodes[node]['infection_prob_1U'] = np.exp(G.nodes[node]['U'] - 0.5) * G.nodes[node]['infection_prob_1']
        G.nodes[node]['infection_prob_2U'] = np.exp(G.nodes[node]['U'] - 0.5) * G.nodes[node]['infection_prob_2']   

        # Calculate individual testing probabilities based on confounders
        G.nodes[node]['testing_prob_1'] *= np.exp(G.nodes[node]['X'] - 0.5) 
        G.nodes[node]['testing_prob_2'] *= np.exp(G.nodes[node]['X'] - 0.5)
        G.nodes[node]['testing_prob_1U'] = np.exp(G.nodes[node]['U'] - 0.5) * G.nodes[node]['testing_prob_1']
        G.nodes[node]['testing_prob_2U'] = np.exp(G.nodes[node]['U'] - 0.5) * G.nodes[node]['testing_prob_2']

def assign_initial_infected(G, num_initial_infected):
    """Assigns initial infected nodes in the graph."""
    initial_infected = random.sample(G.nodes(), np.sum(num_initial_infected))
    for node in initial_infected:
        for ind, node in enumerate(initial_infected):
            if ind < num_initial_infected[0]:
                G.nodes[node]['I1'] = True
                G.nodes[node]['S1'] = False
            else:
                G.nodes[node]['I2'] = True
                G.nodes[node]['S2'] = False

def assign_vaccine(G):
    """Assigns a vaccine to nodes in the graph based on a given probability."""
    for node in G.nodes():
        if random.random() < G.nodes[node]['vaccine_prob']:
            G.nodes[node]['vaccinated'] = True
            
            # Adjust infection probabilities based on vaccine efficacy
            G.nodes[node]['infection_prob_1'] *= (1 - G.nodes[node]['vaccine_efficacy_1'])
            G.nodes[node]['infection_prob_2'] *= (1 - G.nodes[node]['vaccine_efficacy_2'])
            G.nodes[node]['infection_prob_1U'] *= (1 - G.nodes[node]['vaccine_efficacy_1'])
            G.nodes[node]['infection_prob_2U'] *= (1 - G.nodes[node]['vaccine_efficacy_2'])
        else:
            G.nodes[node]['vaccinated'] = False

def simulate_outbreaks(G, steps, plot=True, print_progress=True):
    """Simulates disease outbreaks in the graph over a number of steps."""
    for step in range(steps):
        
        for node in G.nodes():
            # If infected with test negative pathogen
            if G.nodes[node]['I1']:
                # Recover after a certain number of steps
                if random.random() < G.nodes[node]['recovery_prob_1']:
                    G.nodes[node]['R1'] = True
                    G.nodes[node]['I1'] = False
                # Spread infection to neighbors if they are susceptible
                for neighbor in G.neighbors(node):
                    if G.nodes[neighbor]['S1']:
                        if step < 20:  # Only measured confounder in the first 20 steps
                            if random.random() < G.nodes[neighbor]['infection_prob_1']:
                                G.nodes[neighbor]['I1'] = True
                                G.nodes[neighbor]['S1'] = False
                                if random.random() < G.nodes[neighbor]['testing_prob_1'] and not G.nodes[neighbor]['T2']:
                                    G.nodes[neighbor]['T1'] = True
                                    G.nodes[neighbor]['time1'] = step
                        else:  # After 20 steps, activate unmeasured confounder
                            if random.random() < G.nodes[neighbor]['infection_prob_1U']:
                                G.nodes[neighbor]['I1'] = True
                                G.nodes[neighbor]['S1'] = False
                                if random.random() < G.nodes[neighbor]['testing_prob_1U'] and not G.nodes[neighbor]['T2']:
                                    G.nodes[neighbor]['T1'] = True
                                    G.nodes[neighbor]['time1'] = step

            # If infected with test positive pathogen
            if G.nodes[node]['I2']:
                # Recover after a certain number of steps
                if random.random() < G.nodes[node]['recovery_prob_2']:
                    G.nodes[node]['R2'] = True
                    G.nodes[node]['I2'] = False
                # Spread infection to neighbors if they are susceptible
                for neighbor in G.neighbors(node):
                    if G.nodes[neighbor]['S2']:
                        if step < 20:  # Only measured confounder in the first 20 steps
                            if random.random() < G.nodes[neighbor]['infection_prob_2']:
                                    G.nodes[neighbor]['I2'] = True
                                    G.nodes[neighbor]['S2'] = False
                                    if random.random() < G.nodes[neighbor]['testing_prob_2'] and not G.nodes[neighbor]['T1']:
                                        G.nodes[neighbor]['T2'] = True
                                        G.nodes[neighbor]['time2'] = step
                        else: # After 20 steps, activate unmeasured confounder
                            if random.random() < G.nodes[neighbor]['infection_prob_2U']:
                                    G.nodes[neighbor]['I2'] = True
                                    G.nodes[neighbor]['S2'] = False
                                    if random.random() < G.nodes[neighbor]['testing_prob_2U'] and not G.nodes[neighbor]['T1']:
                                        G.nodes[neighbor]['T2'] = True
                                        G.nodes[neighbor]['time2'] = step
            # If untested update follow up times
            if not G.nodes[node]['T1']:
                G.nodes[node]['time1'] += 1
            if not G.nodes[node]['T2']:
                G.nodes[node]['time2'] += 1
            
        # Initialize arrays to track infections over time (move this outside the loop)
        if step == 0:
            infected_1_over_time = []
            infected_2_over_time = []
            tested_1_over_time = []
            tested_2_over_time = []
            tested_1_over_time_vaccinated = []
            tested_2_over_time_vaccinated = []
            tested_1_over_time_unvaccinated = []
            tested_2_over_time_unvaccinated = []

        # Track epidemic curve by calculating the number of infected nodes
        num_infected_1 = sum(1 for n in G.nodes() if G.nodes[n]['I1'])
        num_infected_2 = sum(1 for n in G.nodes() if G.nodes[n]['I2'])
        infected_1_over_time.append(num_infected_1)
        infected_2_over_time.append(num_infected_2)

        # Track the number of tested nodes
        num_tested_1 = sum(1 for n in G.nodes() if G.nodes[n]['T1'])
        num_tested_2 = sum(1 for n in G.nodes() if G.nodes[n]['T2'])
        num_tested_1_vaccinated = sum(1 for n in G.nodes() if G.nodes[n]['T1'] and G.nodes[n]['vaccinated'])
        num_tested_2_vaccinated = sum(1 for n in G.nodes() if G.nodes[n]['T2'] and G.nodes[n]['vaccinated'])
        num_tested_1_unvaccinated = sum(1 for n in G.nodes() if G.nodes[n]['T1'] and not G.nodes[n]['vaccinated'])
        num_tested_2_unvaccinated = sum(1 for n in G.nodes() if G.nodes[n]['T2'] and not G.nodes[n]['vaccinated'])
        tested_1_over_time.append(num_tested_1)
        tested_2_over_time.append(num_tested_2)
        tested_1_over_time_vaccinated.append(num_tested_1_vaccinated)
        tested_2_over_time_vaccinated.append(num_tested_2_vaccinated)
        tested_1_over_time_unvaccinated.append(num_tested_1_unvaccinated)
        tested_2_over_time_unvaccinated.append(num_tested_2_unvaccinated)

        # Print the number of infected and tested nodes at each step
        if step % 10 == 0 and print_progress:  # Print every 10 steps
            print(f"Step {step}: Infected (Test Neg): {num_infected_1}, Infected (Test Pos): {num_infected_2}, \n\tTotal Tested (Neg): {num_tested_1}, Total Tested (Pos): {num_tested_2}")

        # Plot curves at the last step
        if step == steps - 1 and plot:
            # Plot epidemic curve
            plt.figure(figsize=(10, 5))
            plt.plot(range(steps), infected_1_over_time, label='Test Negative Infected')
            plt.plot(range(steps), infected_2_over_time, label='Test Positive Infected')
            plt.xlabel('Time Steps')
            plt.ylabel('Number of Infected Nodes')
            plt.title('Epidemic Curve')
            plt.legend()
            plt.show()
            
            # Plot testing curve
            plt.figure(figsize=(10, 5))
            plt.plot(range(steps), tested_1_over_time, label='Test Negative Tested')
            plt.plot(range(steps), tested_2_over_time, label='Test Positive Tested')
            plt.xlabel('Time Steps')
            plt.ylabel('Number of Tested Nodes')
            plt.title('Testing Curve')
            plt.legend()
            plt.show()
            
            # Plot testing curve by vaccination status
            plt.figure(figsize=(10, 5))
            plt.plot(range(steps), tested_1_over_time_vaccinated, label='Test Negative Tested Vaccinated', color='red', linestyle='--')
            plt.plot(range(steps), tested_2_over_time_vaccinated, label='Test Positive Tested Vaccinated', color='red', linestyle='-')
            plt.plot(range(steps), tested_1_over_time_unvaccinated, label='Test Negative Tested Unvaccinated', color='blue', linestyle='--')
            plt.plot(range(steps), tested_2_over_time_unvaccinated, label='Test Positive Tested Unvaccinated', color='blue', linestyle='-')
            plt.xlabel('Time Steps')
            plt.ylabel('Number of Tested Nodes')
            plt.title('Testing Curve by Vaccination Status')
            plt.legend()
            plt.show()

    return G

def estimate_models(G, print_results=True):
    """Estimates models based on the graph's node attributes."""
    # Create a DataFrame from the graph's node attributes
    data = pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient='index')
    
    # Create time variable that is the minimum of time1 and time2
    data['time'] = data[['time1', 'time2']].min(axis=1)
    data['event1'] = np.where(data['T1'] & (data['time1'] < data['time2']), 1, 0)
    data['event2'] = np.where(data['T2'] & (data['time2'] < data['time1']), 1, 0)

    # Convert data to long format for survival analysis
    df1 = data[['time', 'event1', 'vaccinated', 'X']].copy()
    df2 = data[['time', 'event2', 'vaccinated', 'X']].copy()
    df = data[['time', 'event2', 'vaccinated', 'X', 'U']].copy()
    # Test-negative design = subset data to rows where either T1 or T2 is true
    tnd = data[(data['T1'] == True) | (data['T2'] == True)][['time', 'event2', 'vaccinated', 'X']].copy()

    # Fit cause-specific cox proportional hazards models for each pathogen
    model_1 = CoxPHFitter()
    model_1.fit(df1, duration_col='time', event_col='event1')
    model_2 = CoxPHFitter()
    model_2.fit(df2, duration_col='time', event_col='event2')
    
    # Fit model with confounders
    model = CoxPHFitter()
    model.fit(df, duration_col='time', event_col='event2')

    # Fit logistic model for test negative design
    tnd_model = LogisticRegression(penalty=None)
    tnd_model.fit(tnd[['vaccinated', 'X']], tnd['event2'])

    # Extract and print hazard ratios for vaccination status
    hr_1 = np.exp(model_1.params_)
    hr_2 = np.exp(model_2.params_)
    hr = np.exp(model.params_)
    hr_tnd = np.exp(tnd_model.coef_)[0]
    
    if print_results:
        print("Hazard Ratios for Test Negative Pathogen:\n", hr_1)
        print("Hazard Ratios for Test Positive Pathogen:\n", hr_2)
        print("Hazard Ratios with Unmeasured Confounder:\n", hr)
        print("DiD:\n", hr_2 / hr_1)
        print("TND:\n", hr_tnd)

    # Return hazard ratio estimates for vaccination status
    return hr_1['vaccinated'], hr_2['vaccinated'], hr['vaccinated'], hr_2['vaccinated'] / hr_1['vaccinated'], hr_tnd[0]