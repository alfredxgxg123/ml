#include "grid_world.h"
#include "q_learning_agent.h"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "Reinforcement Learning Demo - GridWorld with Q-Learning\n";
    std::cout << "========================================================\n\n";

    // Create environment
    rl::GridWorld env(4, 4, {0, 0}, {3, 3}, {{1, 1}});

    // Create agent
    rl::QLearningAgent agent(env.get_action_space_size(),
                             0.1,   // learning rate
                             0.99,  // discount factor
                             0.1);  // epsilon

    std::cout << "Environment: 4x4 GridWorld\n";
    std::cout << "Start: (0,0), Goal: (3,3), Obstacle: (1,1)\n";
    std::cout << "Actions: 0=Up, 1=Down, 2=Left, 3=Right\n\n";

    // Training parameters
    const int num_episodes = 100;
    const int max_steps = 50;

    std::cout << "Training for " << num_episodes << " episodes...\n";

    for (int episode = 0; episode < num_episodes; ++episode) {
        auto state = env.reset();
        double total_reward = 0.0;
        int steps = 0;

        for (int step = 0; step < max_steps; ++step) {
            int action = agent.select_action(state);
            auto result = env.step(action);

            agent.update(state, action, result.reward, result.next_state, result.done);

            total_reward += result.reward;
            state = result.next_state;
            steps = step + 1;

            if (result.done) {
                break;
            }
        }

        if ((episode + 1) % 10 == 0) {
            std::cout << "Episode " << std::setw(3) << (episode + 1)
                     << " - Steps: " << std::setw(2) << steps
                     << " - Total Reward: " << std::fixed << std::setprecision(2)
                     << total_reward << "\n";
        }
    }

    std::cout << "\nTraining complete!\n";
    std::cout << "\nNote: Currently all functions are skeletons.\n";
    std::cout << "Implement the TODO sections to see actual learning!\n";

    return 0;
}
