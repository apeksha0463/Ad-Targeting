# EC2 deployment

The app needs only Python and ~5 MB of data from `ui_data/`, so a **t3.small**
(2 GB RAM) is enough. Steps:

1. **Launch** an instance: Amazon Linux 2023 (or Ubuntu 24.04), t3.small, 16 GB gp3.
2. **Security group**: allow TCP **8501** from your IP (or the class network) and SSH 22 from your IP only.
3. **User data**: paste `deploy/ec2_user_data.sh` into *Advanced details -> User data*.
   On an existing instance run `sudo bash deploy/ec2_user_data.sh` instead.
4. Open `http://<public-ip>:8501`.

Useful commands on the instance:

```
sudo systemctl status ad-targeting        # is it running?
sudo journalctl -u ad-targeting -f        # live logs
sudo bash /opt/ad-targeting/deploy/ec2_user_data.sh   # update to latest main and restart
tail /opt/ad-targeting/logs/feedback.jsonl            # user feedback
```

OpenSearch / Neptune settings go in `/opt/ad-targeting/.env` (copied from `.env.example`).
Give the instance an IAM role for SigV4 access instead of storing AWS keys.
