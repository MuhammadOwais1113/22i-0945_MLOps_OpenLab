# Azure VM deployment record (2026-12-05)

Transcribed from the Azure portal Run command output and browser checks. Not a screenshot.

Image: ghcr.io/muhammadowais1113/22i-0945_mlops_openlab:sha-b967a0b4af4d

```
SERVICE        STATUS
alertmanager   Up About a minute
app            Up About a minute (healthy)
grafana        Up About a minute
mlflow         Up About a minute (healthy)
prometheus     Up About a minute
```

Requests to the public address from a browser on the student's computer:

```
GET http://20.204.18.79:8000/health             {"status":"ok","roll_no":"22i-0945"}
GET http://20.204.18.79:8000/ready              {"ready":true,"model_version":"nvda-v1"}
GET http://20.204.18.79:8000/prediction/latest  404 {"error_code":"NOT_FOUND","message":"no prediction attempted"}
```

Not tested: reboot recovery, replay mode on this server, Slack alerts from this server.
