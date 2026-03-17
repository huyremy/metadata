import requests
import argparse
from datetime import datetime, timezone

def calculate_dev_points(username, token=None):
    """
    Calculates Dev Points based on GitHub statistics to check Seed plan eligibility.
    """
    headers = {'Accept': 'application/vnd.github.v3+json'}
    if token:
        headers['Authorization'] = f'token {token}'

    print(f"Fetching data for GitHub user: {username}...\n")

    try:
        # 1. Fetch User Info (Account age, Public repos)
        user_url = f'https://api.github.com/users/{username}'
        user_response = requests.get(user_url, headers=headers)
        user_response.raise_for_status()
        user_data = user_response.json()

        # Calculate Account Age Points
        created_at = datetime.strptime(user_data['created_at'], '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        months_old = (now.year - created_at.year) * 12 + now.month - created_at.month
        age_points = min(months_old * 0.5, 6.0)

        # Calculate Public Repos Points
        repos_count = user_data.get('public_repos', 0)
        repo_points = min(repos_count * 0.5, 1.0)

        # 2. Fetch Repositories (for GitHub Stars received)
        repos_url = f'https://api.github.com/users/{username}/repos?per_page=100'
        repos_response = requests.get(repos_url, headers=headers)
        repos_response.raise_for_status()
        repos_data = repos_response.json()
        
        total_stars = sum(repo.get('stargazers_count', 0) for repo in repos_data)
        star_points = min(total_stars * 0.1, 5.0)

        # 3. Fetch Commits
        search_headers = headers.copy()
        search_headers['Accept'] = 'application/vnd.github.cloak-preview+json'
        commits_url = f'https://api.github.com/search/commits?q=author:{username}'
        
        commits_response = requests.get(commits_url, headers=search_headers)
        commits_response.raise_for_status()
        commits_count = commits_response.json().get('total_count', 0)
        
        commit_points = min(commits_count * 0.1, 2.0)

        # Total Calculation
        total_points = age_points + repo_points + star_points + commit_points

        # Output Results
        print("-" * 45)
        print("SEED PLAN QUALIFICATION (DEV POINTS)")
        print("-" * 45)
        print(f"Account Age  : {months_old} months -> {age_points:.1f} pts (max 6)")
        print(f"Commits      : {commits_count} commits -> {commit_points:.1f} pts (max 2)")
        print(f"Public Repos : {repos_count} repos -> {repo_points:.1f} pts (max 1)")
        print(f"GitHub Stars : {total_stars} stars -> {star_points:.1f} pts (max 5)")
        print("-" * 45)
        print(f"Total Score  : {total_points:.1f} / 14.0 pts")
        
        if total_points >= 8.0:
            print("Status       : ELIGIBLE for Seed Plan (8+ points achieved)")
        else:
            print(f"Status       : INELIGIBLE (Needs {8.0 - total_points:.1f} more points)")
            
    except requests.exceptions.HTTPError as err:
        print(f"HTTP Error occurred: {err}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate GitHub Dev Points for the Seed plan.")
    parser.add_argument("username", help="The GitHub username to calculate points for")
    parser.add_argument("-t", "--token", help="Optional: GitHub Personal Access Token to bypass strict rate limits", default=None)
    
    args = parser.parse_args()
    
    calculate_dev_points(args.username, args.token)