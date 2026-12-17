# CloudSentinel AI — AWS CloudWatch Setup, Skew & Cleanup Guide (Phase 5A)

> **Important Guardrail:** Phase 5A implements configuration, metric contracts, IAM policy templates, and local mock telemetry without creating AWS resources or incurring charges. Real AWS inference outputs must be treated as **experimental** until calibrated and validated on labeled real-world infrastructure telemetry.

---

## 1. Metric Architecture & Source Separation

| ML Feature Column | Source Category | CloudWatch Namespace | Metric Name | Statistic | Unit Conversion / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `cpu_utilization_pct` | Native EC2 | `AWS/EC2` | `CPUUtilization` | `Average` | Direct `Percent` (`[0, 100]`) |
| `network_in_mbps` | Native EC2 | `AWS/EC2` | `NetworkIn` | `Sum` | `Bytes` over 60s -> `(bytes * 8) / (60 * 1e6)` Mbps |
| `network_out_mbps` | Native EC2 | `AWS/EC2` | `NetworkOut` | `Sum` | `Bytes` over 60s -> `(bytes * 8) / (60 * 1e6)` Mbps |
| `memory_utilization_pct` | CloudWatch Agent | `CWAgent` | `mem_used_percent` | `Average` | Direct `Percent` (`[0, 100]`) |
| `disk_utilization_pct` | CloudWatch Agent | `CWAgent` | `disk_used_percent` | `Average` | Direct `Percent`; requires `path` & `fstype` dims |
| `response_latency_ms` | Application Custom | `CloudSentinel/Application` | `ResponseLatencyMs` | `Average` | Mean ms per 1-minute bucket |
| `error_rate_pct` | Application Custom | `CloudSentinel/Application` | `ErrorRatePercent` | `Average` | Per-minute 5xx/error percentage (`[0, 100]`) |
| `request_count` | Application Custom | `CloudSentinel/Application` | `RequestCount` | `Sum` | Total requests per 60s minute |

### Aggregation Semantics Notes
- **ResponseLatencyMs (`Average`):** Matches the per-minute mean latency used in Phase 2/3 synthetic telemetry. Tail latency (`p95`/`p99`) is not included in the 8-feature model schema and would require retraining if added later.
- **ErrorRatePercent (`Average`):** Assumes the application emits one pre-aggregated percentage per minute (or balanced sub-minute intervals). Where request volume fluctuates sharply within a minute, emitting raw `ErrorCount` + `RequestCount` (`Sum`) and computing `100 * ErrorCount / RequestCount` is exact and can be adopted in a future schema revision.

---

## 2. AWS Console Configuration Steps (Manual Deployment Only)

### Step 1 — Create Least-Privilege IAM Policies & Roles
1. Open **AWS Console -> IAM -> Policies -> Create policy -> JSON**.
2. Create the **Collector Reader Policy** from `infra/aws/iam-telemetry-reader-policy.json` (`cloudwatch:GetMetricData`, `cloudwatch:ListMetrics`, `ec2:DescribeInstances`).
3. Create the **Agent & App Metric Publisher Policy** from `infra/aws/iam-cwagent-app-publisher-policy.json` (`cloudwatch:PutMetricData` scoped to `CWAgent` and `CloudSentinel/Application`).
4. **Additional deployment-time permissions (only if needed when deploying):**
   - Attach `AmazonSSMManagedInstanceCore` (or scoped `ssm:GetParameter`) to the EC2 role only if storing the CloudWatch Agent config in SSM Parameter Store.
   - Add `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents` only if shipping agent/app logs to CloudWatch Logs.
   - Grant `iam:PassRole` on the deploying CI/CD/admin identity to attach the EC2 instance profile.
5. For local development without EC2 IAM roles, configure an AWS CLI SSO/named profile (`aws configure sso`) and set `AWS_PROFILE` in `.env`. Never hardcode `AWS_ACCESS_KEY_ID` or `AWS_SECRET_ACCESS_KEY`.

### Step 2 — Enable EC2 1-Minute Detailed Monitoring (Billable)
1. Open **EC2 Console -> Instances**, select target instance(s).
2. Choose **Actions -> Monitor and troubleshoot -> Manage detailed monitoring**.
3. Enable **Detailed monitoring** (1-minute granularity) so `AWS/EC2` metrics align with the `60`-second period required by CloudSentinel's causal rolling-15 feature pipeline.

### Step 3 — Install & Start CloudWatch Agent on EC2
1. Attach the IAM role containing `iam-cwagent-app-publisher-policy.json` to the EC2 instance.
2. Install `amazon-cloudwatch-agent` on the instance (e.g., `sudo yum install -y amazon-cloudwatch-agent` on Amazon Linux).
3. Copy `infra/aws/cloudwatch-agent-config.json` to `/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json` (adjust `"resources"` and `CLOUDWATCH_DISK_PATH` / `CLOUDWATCH_DISK_FSTYPE` in `.env` if your root mount differs).
4. Start the agent:
   ```bash
   sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
     -a fetch-config -m ec2 -s \
     -c file:/opt/aws/amazon-cloudwatch-agent/etc/amazon-cloudwatch-agent.json
   ```

### Step 4 — Publish Application-Level Metrics
Configure your application or sidecar (following `infra/aws/application-metrics-config.json`) to emit `ResponseLatencyMs`, `ErrorRatePercent`, and `RequestCount` every 60 seconds to namespace `CloudSentinel/Application` with dimension `InstanceId`.

### Step 5 — Switch Local Collector to AWS Mode
In `.env`:
```dotenv
TELEMETRY_MODE=aws
AWS_REGION=us-east-1
AWS_PROFILE=your-readonly-profile
```
Keep `CLOUDWATCH_INGESTION_DELAY_SECONDS=120` so queries target complete 1-minute buckets after CloudWatch ingestion lag.

---

## 3. Synthetic vs. Real AWS Training-Serving Skew & Limitations

1. **Distribution Shift:** The Phase 3 `StandardScaler`, `IsolationForest`, and `ZScoreThresholdBaseline` were fit exclusively on Phase 2 synthetic normal baselines (`cpu` ~22–65%, `memory` ~40–65%, `disk` ~34–65%, `request_count` ~420–600/min). Real EC2 instances with higher baseline utilization, Linux page-cache behavior, or different traffic volumes will exhibit false positives until retrained/calibrated on real normal AWS telemetry.
2. **5-Minute Basic Monitoring Incompatibility:** Standard EC2 monitoring publishes every 5 minutes. Passing 5-minute data into a 1-minute pipeline causes `CloudWatchTelemetryCollector` to reject irregular intervals rather than silently interpolating missing minutes.
3. **Ingestion Delay & Partial Data:** CloudWatch metrics across `AWS/EC2`, `CWAgent`, and `CloudSentinel/Application` can experience 60–120s ingestion lag. Incomplete minute buckets or `StatusCode="PartialData"` are rejected (`MissingMetricsError`) instead of fabricating missing values.
4. **No Validated Real-World Failure Prediction:** Synthetic test metrics (`IsolationForest` F1 `0.9048`, `ZScoreThresholdBaseline` F1 `0.9366`) validate pipeline mechanics on synthetic scenarios only and **do not** establish real-world production accuracy.

---

## 4. Cost Considerations (Approximate AWS Pricing Drivers)

- **EC2 Detailed Monitoring:** Paid per instance/metric per month for 1-minute resolution (basic 5-minute monitoring is included at no extra charge).
- **Custom Metrics (`CWAgent` + `CloudSentinel/Application`):** Billed per custom metric per month beyond AWS Free Tier (first 10 custom metrics/alarms in free tier for eligible accounts). Here, 5 custom metrics (`mem_used_percent`, `disk_used_percent`, `ResponseLatencyMs`, `ErrorRatePercent`, `RequestCount`) are emitted per instance.
- **CloudWatch `GetMetricData` API:** Billed per 1,000 metrics requested (free tier covers 1,000,000 API requests for `GetMetricStatistics`/basic calls, while `GetMetricData` is billed per metric requested). Batching all 8 metrics per instance into a single `GetMetricData` call minimizes request count.

---

## 5. Resource Cleanup Checklist

When finished testing AWS integration:
1. **Disable EC2 Detailed Monitoring** (`EC2 -> Actions -> Manage detailed monitoring -> Uncheck Enable`).
2. **Stop CloudWatch Agent** on EC2 (`sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl -a stop`) to stop publishing `CWAgent` custom metrics.
3. **Disable Application Metric Publishing** to `CloudSentinel/Application`.
4. **Delete IAM Roles & Policies** created for CloudSentinel (`IAM -> Roles / Policies -> Delete`).
5. **Terminate any temporary EC2 instances** created solely for testing.
