"""Where "view calendar" leads after scheduling a week.

A managed account's posts live in its own profile under our Upload-Post
account. app.upload-post.com/calendar is another login: the customer finds it
empty and believes the scheduled videos were deleted (support)."""
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as f:
        return f.read()


def test_managed_accounts_open_their_own_calendar():
    modal = _read("dashboard/src/components/ScheduleWeekModal.jsx")
    managed, own_key = re.search(
        r"\) : isManaged \? \((.*?)\n            \) : \((.*?)\n            \)\}", modal, re.S).groups()
    assert "onClick={onOpenCalendar}" in managed
    assert "href=" not in managed
    # With their own key the posts are in their own Upload-Post account.
    assert 'href="https://app.upload-post.com/calendar"' in own_key
    assert modal.count("app.upload-post.com/calendar") == 1


def test_the_app_hands_the_modal_the_calendar_of_the_account():
    app = _read("dashboard/src/App.jsx")
    modal = re.search(r"<ScheduleWeekModal(.*?)/>", app, re.S).group(1)
    assert "onOpenCalendar={handleOpenCalendar}" in modal
    handler = re.search(r"const handleOpenCalendar = async \(\) => \{(.*?)\n  \};", app, re.S).group(1)
    assert "'/api/social/connect'" in handler and "window.open(access_url" in handler
