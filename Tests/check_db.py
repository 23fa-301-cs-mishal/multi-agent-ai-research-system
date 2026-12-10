from Database import SessionLocal, Report, User

db = SessionLocal()

try:
    reports = (
        db.query(Report)
        .order_by(Report.created_at.desc())
        .all()
    )

    print("\n========== RESEARCHLY SAVED REPORTS ==========")
    print(f"TOTAL REPORTS: {len(reports)}")

    for index, report in enumerate(reports, start=1):
        user = db.query(User).filter(
            User.id == report.user_id
        ).first()

        print("\n" + "=" * 90)
        print(f"REPORT NUMBER: {index}")
        print(f"REPORT ID: {report.id}")
        print(f"THREAD ID: {report.thread_id}")
        print(f"USER ID: {report.user_id}")
        print(f"USER EMAIL: {user.email if user else 'UNKNOWN'}")
        print(f"FORMAT: {report.report_format}")
        print(f"CRITIC SCORE: {report.critic_score}")
        print(f"APPROVED: {report.report_approved}")
        print(f"CREATED AT: {report.created_at}")

        print("\n---------- COMPLETE REPORT CONTENT ----------\n")
        print(report.report_content or "NO REPORT CONTENT")

        print("\n" + "=" * 90)

finally:
    db.close()