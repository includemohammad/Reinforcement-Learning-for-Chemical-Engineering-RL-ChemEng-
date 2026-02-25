clc;
clear;
close all;

%% Setup the Environment
k = 10;
qs = randn(1, k); 
[~, optimalAction] = max(qs);

N = 1000;
selectAction = zeros(N, 1);
Reward = zeros(N, 1);
epsilon = 0.1;
Q = zeros(1, k);
counter = zeros(1, k);

%% Main Loop
for t = 1:N
    
    maxQ = max(Q);
    A = find(Q == maxQ);
    A = A(randi(numel(A), 1)); 
    
    if rand < epsilon 
        A = randi(k, 1); 
    end 
    
    counter(A) = counter(A) + 1;
    Reward(t) = qs(A) + randn(1);
    selectAction(t, 1) = A;
    
    Q(A) = Q(A) + (1 / counter(A)) * (Reward(t) - Q(A));
    
end 

%% Calculate Metrics for Plotting
% 1. Cumulative % of Optimal Action over time
isOptimal = (selectAction == optimalAction);
optimal_action_percentage = (cumsum(isOptimal) ./ (1:N)') * 100;

% 2. Cumulative Average Reward over time
average_reward = cumsum(Reward) ./ (1:N)';

%% Plotting
figure('Name', 'k-Armed Bandit Performance', 'Color', 'w', 'Position', [100, 100, 800, 400]);

% Plot 1: % Optimal Action
subplot(1, 2, 1);
plot(1:N, optimal_action_percentage, 'b', 'LineWidth', 1.5);
title('Optimal Action Percentage');
xlabel('Steps');
ylabel('% Optimal Action Selected');
ylim([0 100]);
grid on;

% Plot 2: Average Reward
subplot(1, 2, 2);
plot(1:N, average_reward, 'r', 'LineWidth', 1.5);
title('Average Reward Over Time');
xlabel('Steps');
ylabel('Average Reward');
grid on;

% Final Output Print
OAP = mean(isOptimal);
disp(['Optimal Action Percent = ', num2str(OAP * 100), '%']);