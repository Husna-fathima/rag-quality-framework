import argparse

from uuid import UUID

from dotenv import load_dotenv
from langsmith import Client


def submit_feedback(run_id, score, comment):

    client = Client()

    actual_run = client.read_run(
        UUID(run_id)
    )

    feedback = client.create_feedback(
        run_id=actual_run.id,
        key="user_helpfulness",
        score=score,
        comment=comment
    )

    print("Feedback ID:", feedback.id)


if __name__ == "__main__":

    load_dotenv()

    parser = argparse.ArgumentParser()

    parser.add_argument("run_id")

    parser.add_argument(
        "--score",
        type=int,
        choices=[0, 1],
        required=True
    )

    parser.add_argument(
        "--comment",
        default=""
    )

    args = parser.parse_args()

    submit_feedback(
        args.run_id,
        args.score,
        args.comment
    )