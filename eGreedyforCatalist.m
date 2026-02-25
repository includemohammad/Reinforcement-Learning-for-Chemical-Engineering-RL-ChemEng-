clc;
clear;
close all;

%% Process Parameters (Chemical Engineering Example)
k = 10; % Number of available Catalysts
Runs = 500; % Number of times we simulate this whole plant experiment to average out noise
N = 1000; % Number of batches (time steps) per run
epsilon = 0.1; % 10% of the time we test a random catalyst (Exploration)

% True average yield of each catalyst (Unknown to the algorithm)
% Let's say yields are normally distributed around 70% to 90%
true_yields = 70 + 20 * rand(1, k); 
[~, best_catalyst] = max(true_yields);

% Matrices to store results across all runs for smooth plotting
all_optimal_selections = zeros(Runs, N);
all_rewards = zeros(Runs, N);

%% Main Simulation: Running multiple independent experiments
for run = 1:Runs
    Q = zeros(1, k); % Estimated yield for each catalyst
    counter = zeros(1, k); % How many times each catalyst was used
    
    for t = 1:N
        % Epsilon-Greedy Catalyst Selection
        if rand < epsilon
            % Exploration: Try a random catalyst
            A = randi(k, 1);
        else
            % Exploitation: Use the catalyst with the highest estimated yield so far
            maxQ = max(Q);
            A_candidates = find(Q == maxQ);
            A = A_candidates(randi(numel(A_candidates), 1)); % Tie-breaker
        end
        
        % Run the reactor batch and observe the Yield (Reward)
        % The yield has some process noise (e.g., standard deviation of 2%)
        process_noise = 2 * randn(1); 
        reward = true_yields(A) + process_noise;
        
        % Record performance for plotting
        if A == best_catalyst
            all_optimal_selections(run, t) = 1;
        end
        all_rewards(run, t) = reward;
        
        % Update our knowledge (Q-value) about the chosen catalyst
        counter(A) = counter(A) + 1;
        Q(A) = Q(A) + (1 / counter(A)) * (reward - Q(A));
    end
end

%% Average the results over all 500 runs to get smooth learning curves
% 1. Calculate % of times the best catalyst was chosen at each batch step
avg_optimal_selection = mean(all_optimal_selections, 1) * 100;

% 2. Calculate the average reward (yield) received at each batch step
avg_reward_over_time = mean(all_rewards, 1);

%% Plotting the Learning Curves
figure('Name', 'Catalyst Selection - RL Performance', 'Color', 'w', 'Position', [100, 100, 800, 400]);

% Plot 1: How well did it learn to pick the best catalyst?
subplot(1, 2, 1);
plot(1:N, avg_optimal_selection, 'b', 'LineWidth', 2);
title('% Optimal Catalyst Selected');
xlabel('Batch Number (Time)');
ylabel('% Chosen (over 500 runs)');
ylim([0 100]);
grid on;

% Plot 2: How did the process yield improve over time?
subplot(1, 2, 2);
plot(1:N, avg_reward_over_time, 'r', 'LineWidth', 2);
title('Average Process Yield Over Time');
xlabel('Batch Number (Time)');
ylabel('Average Yield (%)');
grid on;

% Display true values for user reference
disp('--- True Catalyst Yields (Unknown to Algorithm) ---');
disp(round(true_yields, 2));
disp(['Best Catalyst is Number: ', num2str(best_catalyst), ' with ', num2str(round(max(true_yields),2)), '% yield.']);