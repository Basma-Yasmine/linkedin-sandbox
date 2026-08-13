from linkedin_sandbox import LinkedInEnv, TemplateAgent


def main() -> None:
    env = LinkedInEnv(max_steps=3, seed=7)
    agent = TemplateAgent()
    observation, _ = env.reset()

    done = False
    while not done:
        action = agent.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        print(action)
        print("reward:", reward)
        print("breakdown:", info["reward_breakdown"])
        print()
        done = terminated or truncated


if __name__ == "__main__":
    main()
