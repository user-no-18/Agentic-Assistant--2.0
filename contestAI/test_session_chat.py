import asyncio
import copy
import json
from datetime import datetime, timedelta

import httpx

from contestAI.chat_logger import ContestChatLogger
from contestAI.rate_limiter import IST, DailyLimitExceeded, DailyRateLimiter
from contestAI.app import app as slim_app
from server import app
from contestAI.session_agent import LLMServiceError
from contestAI.session_store import SessionStore


DEMO_RESPONSE = {
    "success": True,
    "cached": True,
    "source": "Clist",
    "lastUpdated": "2026-12-06T04:00:00.000Z",
    "viewer": {
        "type": "registered",
        "userId": "7d9c2a1b-4e8f-4c21-9b3a-1f2e3d4c5b6a",
        "userName": "Debjyoti Roy",
    },
    "summary": {
        "total": 42,
        "live": 1,
        "today": 4,
        "upcoming": 37,
        "longTerm": 6,
    },
    "filters": {
        "categories": ["DSA & CP", "AI / ML", "Cybersecurity (CTF)"],
        "platforms": ["leetcode.com", "codeforces.com", "codechef.com", "atcoder.jp"],
    },
    "contests": {
        "all": [
            {
                "id": 0.4829104,
                "platform": "leetcode.com",
                "platformColor": "#eab308",
                "logo": "https://s2.googleusercontent.com/s2/favicons?domain=leetcode.com&sz=64",
                "title": "Weekly Contest 430",
                "status": "today",
                "statusLabel": "TODAY!",
                "startDate": "2026-12-06T02:30:00.000Z",
                "time": "8:00 AM IST",
                "duration": 90,
                "level": "Intermediate",
                "isRecommended": True,
                "participants": "24.5K",
                "url": "https://leetcode.com/contest/weekly-contest-430/",
                "category": "DSA & CP",
                "difficulty": "Intermediate",
                "priority": "Hot",
            }
        ],
        "live": [],
        "today": [
            {
                "id": 0.4829104,
                "platform": "leetcode.com",
                "platformColor": "#eab308",
                "logo": "https://s2.googleusercontent.com/s2/favicons?domain=leetcode.com&sz=64",
                "title": "Weekly Contest 430",
                "status": "today",
                "statusLabel": "TODAY!",
                "startDate": "2026-12-06T02:30:00.000Z",
                "time": "8:00 AM IST",
                "duration": 90,
                "level": "Intermediate",
                "isRecommended": True,
                "participants": "24.5K",
                "url": "https://leetcode.com/contest/weekly-contest-430/",
                "category": "DSA & CP",
                "difficulty": "Intermediate",
                "priority": "Hot",
            }
        ],
        "upcoming": [],
    },
    "longTermContests": [
        {
            "id": 99123,
            "platform": "kaggle.com",
            "platformColor": "#20beff",
            "logo": "https://s2.googleusercontent.com/s2/favicons?domain=kaggle.com&sz=64",
            "title": "Winter ML Challenge",
            "status": "live",
            "statusLabel": "LIVE NOW!",
            "startDate": "2026-12-01T00:00:00.000Z",
            "time": "5:30 AM IST",
            "duration": 20160,
            "level": "Intermediate",
            "isRecommended": False,
            "participants": "1.2K",
            "url": "https://kaggle.com/competitions/winter-ml",
            "category": "AI / ML",
            "difficulty": "Intermediate",
            "priority": "More",
        }
    ],
    "analytics": {
        "today": {
            "date": "2026-12-06",
            "totalClicks": 84,
            "totalCalendarSyncs": 31,
            "uniqueRegisteredUsers": 52,
            "byPlatform": [
                {
                    "platform": "LeetCode",
                    "clicks": 41,
                    "calendarSyncs": 18,
                    "uniqueRegisteredUsers": 33,
                    "guestClicks": 8,
                }
            ],
        }
    },
}


async def run_tests() -> None:
    service_calls: list[dict[str, str]] = []

    async def mock_contest_handler(request: httpx.Request) -> httpx.Response:
        # Simulate slight I/O latency so concurrent lock test exercises contention
        await asyncio.sleep(0.02)
        params = dict(request.url.params)
        service_calls.append(params)

        viewer_type = params.get("type")
        user_id = params.get("userId")
        user_name = params.get("userName")

        if viewer_type == "guest" and not user_id and not user_name:
            payload = copy.deepcopy(DEMO_RESPONSE)
            payload["viewer"] = {"type": "guest"}
            return httpx.Response(200, json=payload)

        if user_id and user_name and viewer_type != "guest":
            payload = copy.deepcopy(DEMO_RESPONSE)
            payload["viewer"] = {
                "type": "registered",
                "userId": user_id,
                "userName": user_name,
            }
            return httpx.Response(200, json=payload)

        return httpx.Response(400, json={"error": "Invalid query params"})

    def fake_responder(system_instruction: str, history: list[dict[str, str]], user_message: str) -> str:
        # Verify the ErithX prompt, field meanings, and pruned contest JSON are injected
        assert "ErithX Contest Advisor" in system_instruction
        assert "Weekly Contest 430" in system_instruction
        assert "Winter ML Challenge" in system_instruction
        assert "platformColor" not in system_instruction
        assert "otherFromAll" not in system_instruction
        assert "totalCalendarSyncs" not in system_instruction
        assert "byPlatform" not in system_instruction
        assert system_instruction.count("Weekly Contest 430") == 1
        if user_message == "FAIL_LLM":
            raise LLMServiceError("Simulated Groq failure")
        return f"history={len(history)} | reply_to={user_message}"

    async def fake_stream_responder(system_instruction: str, history: list[dict[str, str]], user_message: str):
        assert "ErithX Contest Advisor" in system_instruction
        assert "totalCalendarSyncs" not in system_instruction
        if user_message == "BOOM":
            yield "partial "
            raise RuntimeError("Simulated mid-stream failure")
        for token in ["Top ", "pick: ", f"Weekly Contest 430 (h={len(history)})"]:
            yield token

    mock_http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_contest_handler))
    test_logger = ContestChatLogger(in_memory_only=True)
    app.state.session_store = SessionStore(ttl_seconds=3600)
    app.state.rate_limiter = DailyRateLimiter(max_per_day=4)
    app.state.chat_logger = test_logger
    app.state.contest_http_client = mock_http_client
    app.state.session_responder = fake_responder
    app.state.session_stream_responder = fake_stream_responder

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 1. Validation rules -> 400 cases
            for bad_payload in [
                {"sessionId": "bad-1", "message": "hi"},
                {"sessionId": "bad-2", "message": "hi", "userId": "u1"},
                {"sessionId": "bad-3", "message": "hi", "type": "guest", "userId": "u1"},
            ]:
                resp = await client.post("/api/sessions/chat", json=bad_payload)
                assert resp.status_code == 400, f"Expected 400 for {bad_payload}, got {resp.status_code}"
            assert len(service_calls) == 0, "Invalid requests must not call microservice"

            # 2. Registered user session: 3 messages -> 1 microservice fetch
            reg_params = {
                "sessionId": "sess-debjyoti",
                "userId": "7d9c2a1b-4e8f-4c21-9b3a-1f2e3d4c5b6a",
                "userName": "Debjyoti Roy",
            }
            r1 = await client.post("/api/sessions/chat", json={**reg_params, "message": "What is today?"})
            assert r1.status_code == 200, r1.text
            d1 = r1.json()
            assert d1["cacheHit"] is False
            assert d1["apiFetchCount"] == 1
            assert d1["viewer"]["type"] == "registered"
            assert d1["reply"] == "history=0 | reply_to=What is today?"

            # Turn 2: omit userId/userName to verify resuming by sessionId works
            r2 = await client.post("/api/sessions/chat", json={"sessionId": "sess-debjyoti", "message": "Total contests?"})
            assert r2.status_code == 200, r2.text
            d2 = r2.json()
            assert d2["cacheHit"] is True
            assert d2["apiFetchCount"] == 1
            assert d2["reply"] == "history=2 | reply_to=Total contests?"

            # Turn 3: include matching userId/userName
            r3 = await client.post("/api/sessions/chat", json={**reg_params, "message": "And clicks today?"})
            assert r3.status_code == 200, r3.text
            assert r3.json()["cacheHit"] is True
            assert len(service_calls) == 1
            assert service_calls[0] == {
                "userName": "Debjyoti Roy",
                "userId": "7d9c2a1b-4e8f-4c21-9b3a-1f2e3d4c5b6a",
            }

            # 3. Cross-user access blocked (403)
            r_cross = await client.post(
                "/api/sessions/chat",
                json={
                    "sessionId": "sess-debjyoti",
                    "userId": "other-user-999",
                    "userName": "Other User",
                    "message": "Sneaky read",
                },
            )
            assert r_cross.status_code == 403

            # 4. Separate Guest session -> 1 more fetch (total 2)
            r_guest = await client.post(
                "/api/sessions/chat",
                json={"sessionId": "sess-guest", "type": "guest", "message": "Show guest summary"},
            )
            assert r_guest.status_code == 200
            dg = r_guest.json()
            assert dg["cacheHit"] is False
            assert dg["viewer"] == {"type": "guest"}
            assert dg["reply"] == "history=0 | reply_to=Show guest summary"
            assert len(service_calls) == 2
            assert service_calls[1] == {"type": "guest"}

            # 5. Concurrent requests on a brand-new session -> still only 1 fetch
            concurrent_payload = {
                "sessionId": "sess-concurrent",
                "userId": "user-conc-1",
                "userName": "Alice",
                "message": "Hello",
            }
            res_a, res_b = await asyncio.gather(
                client.post("/api/sessions/chat", json=concurrent_payload),
                client.post("/api/sessions/chat", json=concurrent_payload),
            )
            assert res_a.status_code == 200 and res_b.status_code == 200
            hits = sorted([res_a.json()["cacheHit"], res_b.json()["cacheHit"]])
            assert hits == [False, True], f"Expected one miss and one hit, got {hits}"
            assert len(service_calls) == 3

            # 6. Inspect and delete session
            info = await client.get("/api/sessions/sess-debjyoti")
            assert info.status_code == 200
            assert info.json()["messageCount"] == 6

            listed = await client.get("/api/sessions")
            assert listed.status_code == 200
            assert listed.json()["count"] == 3

            deleted = await client.delete("/api/sessions/sess-debjyoti")
            assert deleted.status_code == 200
            assert (await client.get("/api/sessions/sess-debjyoti")).status_code == 404

            # 7. Test POST /api/sessions/init followed by chat (still 1 fetch)
            init_resp = await client.post(
                "/api/sessions/init",
                json={"sessionId": "sess-init", "type": "guest"},
            )
            assert init_resp.status_code == 200
            assert init_resp.json()["cacheHit"] is False
            chat_after_init = await client.post(
                "/api/sessions/chat",
                json={"sessionId": "sess-init", "message": "Which long term contest is live?"},
            )
            assert chat_after_init.status_code == 200
            assert chat_after_init.json()["cacheHit"] is True
            assert len(service_calls) == 4

            # 8. Test POST /api/sessions/chat/stream SSE events + history persistence
            stream_headers = {"X-Forwarded-For": "203.0.113.5"}
            assert (
                await client.post(
                    "/api/sessions/chat/stream",
                    headers=stream_headers,
                    json={"sessionId": "bad-stream", "message": "hi"},
                )
            ).status_code == 400

            async with client.stream(
                "POST",
                "/api/sessions/chat/stream",
                headers=stream_headers,
                json={"sessionId": "sess-stream", "type": "guest", "message": "Stream top pick"},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert stream_resp.headers["content-type"].startswith("text/event-stream")
                raw_body = (await stream_resp.aread()).decode("utf-8")

            events = [
                json.loads(line[6:])
                for line in raw_body.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            assert events[0]["type"] == "meta" and events[0]["cacheHit"] is False
            assert events[0]["quota"]["remaining"] == 3
            deltas = [e["text"] for e in events if e["type"] == "delta"]
            assert "".join(deltas) == "Top pick: Weekly Contest 430 (h=0)"
            done_evt = events[-1]
            assert done_evt["type"] == "done"
            assert done_evt["timingMs"]["totalMs"] >= 0
            assert done_evt["timingMs"]["ttfbMs"] is not None

            # Follow-up streamed turn should be cacheHit=True with history=2
            async with client.stream(
                "POST",
                "/api/sessions/chat/stream",
                headers=stream_headers,
                json={"sessionId": "sess-stream", "message": "Again"},
            ) as stream_resp2:
                assert stream_resp2.status_code == 200
                raw_body2 = (await stream_resp2.aread()).decode("utf-8")
            events2 = [
                json.loads(line[6:])
                for line in raw_body2.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            assert events2[0]["cacheHit"] is True
            assert events2[0]["quota"]["remaining"] == 2
            assert "".join(e["text"] for e in events2 if e["type"] == "delta") == "Top pick: Weekly Contest 430 (h=2)"

            # Mid-stream error emits error event, does NOT save partial turn, and refunds quota
            async with client.stream(
                "POST",
                "/api/sessions/chat/stream",
                headers=stream_headers,
                json={"sessionId": "sess-stream", "message": "BOOM"},
            ) as stream_err:
                assert stream_err.status_code == 200
                raw_err = (await stream_err.aread()).decode("utf-8")
            err_events = [
                json.loads(line[6:])
                for line in raw_err.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            assert err_events[-1]["type"] == "error"
            assert (await client.get("/api/sessions/sess-stream")).json()["messageCount"] == 4
            # Verify slot was refunded (still 2 used -> next request gets remaining=1)
            async with client.stream(
                "POST",
                "/api/sessions/chat/stream",
                headers=stream_headers,
                json={"sessionId": "sess-stream", "message": "After refund"},
            ) as stream_after:
                assert stream_after.status_code == 200
                raw_after = (await stream_after.aread()).decode("utf-8")
            after_events = [
                json.loads(line[6:])
                for line in raw_after.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            assert after_events[0]["quota"]["used"] == 3
            assert after_events[0]["quota"]["remaining"] == 1
            assert len(service_calls) == 5

            # 9. Daily rate limit (4/day per registered user & per guest IP, with refund on error)
            app.state.rate_limiter = DailyRateLimiter(max_per_day=4)

            # 9a. Registered user gets 4 chats across different sessions; failed LLM refunds slot
            for idx in range(1, 5):
                q_resp = await client.post(
                    "/api/sessions/chat",
                    json={
                        "sessionId": f"q-reg-s{1 if idx <= 2 else 2}",
                        "userId": "quota-user-1",
                        "userName": "Quota User",
                        "message": f"msg {idx}",
                    },
                )
                assert q_resp.status_code == 200, q_resp.text
                assert q_resp.json()["quota"]["remaining"] == 4 - idx

            # 5th message blocked with 429 on both /chat and /chat/stream
            blocked_chat = await client.post(
                "/api/sessions/chat",
                json={"sessionId": "q-reg-s2", "message": "msg 5"},
            )
            assert blocked_chat.status_code == 429
            assert int(blocked_chat.headers["retry-after"]) >= 1

            blocked_stream = await client.post(
                "/api/sessions/chat/stream",
                json={"sessionId": "q-reg-s1", "message": "msg 5 stream"},
            )
            assert blocked_stream.status_code == 429

            # 9b. Failed LLM call does not burn daily quota
            fail_resp = await client.post(
                "/api/sessions/chat",
                json={
                    "sessionId": "q-refund",
                    "userId": "quota-user-refund",
                    "userName": "Refund User",
                    "message": "FAIL_LLM",
                },
            )
            assert fail_resp.status_code == 503
            ok_after_fail = await client.post(
                "/api/sessions/chat",
                json={"sessionId": "q-refund", "message": "recovered"},
            )
            assert ok_after_fail.status_code == 200
            assert ok_after_fail.json()["quota"]["used"] == 1
            assert ok_after_fail.json()["quota"]["remaining"] == 3

            # 9c. Guest rate limit is isolated per IP (X-Forwarded-For)
            for idx in range(4):
                g_ok = await client.post(
                    "/api/sessions/chat",
                    headers={"X-Forwarded-For": "203.0.113.10"},
                    json={"sessionId": f"q-g1-{idx}", "type": "guest", "message": "hi"},
                )
                assert g_ok.status_code == 200
            g_blocked = await client.post(
                "/api/sessions/chat",
                headers={"X-Forwarded-For": "203.0.113.10"},
                json={"sessionId": "q-g1-0", "type": "guest", "message": "5th"},
            )
            assert g_blocked.status_code == 429

            g_other_ip = await client.post(
                "/api/sessions/chat",
                headers={"X-Forwarded-For": "203.0.113.99"},
                json={"sessionId": "q-g2", "type": "guest", "message": "first for ip 2"},
            )
            assert g_other_ip.status_code == 200
            assert g_other_ip.json()["quota"]["remaining"] == 3

            # 9d. Midnight IST rollover resets daily quota
            day1 = datetime(2026, 12, 11, 23, 55, tzinfo=IST)
            day2 = day1 + timedelta(minutes=10)
            rollover_limiter = DailyRateLimiter(max_per_day=4)
            for _ in range(4):
                await rollover_limiter.reserve("user:rollover", now=day1)
            try:
                await rollover_limiter.reserve("user:rollover", now=day1)
                raise AssertionError("Expected DailyLimitExceeded before midnight")
            except DailyLimitExceeded as exc:
                assert exc.retry_after == 300
            after_midnight = await rollover_limiter.reserve("user:rollover", now=day2)
            assert after_midnight["used"] == 1
            assert after_midnight["remaining"] == 3

            # 10. Slim production entrypoint (app.py) + health/ready + lock cleanup + /log-contest-ai
            slim_logger = ContestChatLogger(in_memory_only=True)
            slim_app.state.session_store = SessionStore(ttl_seconds=3600)
            slim_app.state.rate_limiter = DailyRateLimiter(max_per_day=4)
            slim_app.state.chat_logger = slim_logger
            slim_app.state.contest_http_client = mock_http_client
            slim_app.state.session_responder = fake_responder
            slim_app.state.session_stream_responder = fake_stream_responder

            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=slim_app),
                base_url="http://slimserver",
            ) as slim_client:
                assert (await slim_client.get("/health")).status_code == 200
                ready_resp = await slim_client.get("/health/ready")
                assert ready_resp.status_code == 200
                assert ready_resp.json() == {"status": "ready"}
                assert (await slim_client.get("/metrics")).status_code == 200

                slim_chat = await slim_client.post(
                    "/api/sessions/chat",
                    json={"sessionId": "slim-1", "type": "guest", "message": "Best contest?"},
                )
                assert slim_chat.status_code == 200
                assert slim_chat.json()["cacheHit"] is False

                async with slim_client.stream(
                    "POST",
                    "/api/sessions/chat/stream",
                    json={"sessionId": "slim-1", "message": "Again"},
                ) as slim_stream:
                    assert slim_stream.status_code == 200
                    slim_raw = (await slim_stream.aread()).decode("utf-8")
                slim_evts = [
                    json.loads(line[6:])
                    for line in slim_raw.strip().split("\n\n")
                    if line.startswith("data: ")
                ]
                assert slim_evts[0]["cacheHit"] is True
                assert slim_evts[-1]["type"] == "done"

                # CORS preflight for https://erithx.dev and subdomains
                for origin in ("https://erithx.dev", "https://www.erithx.dev"):
                    cors_resp = await slim_client.options(
                        "/api/sessions/chat/stream",
                        headers={
                            "Origin": origin,
                            "Access-Control-Request-Method": "POST",
                        },
                    )
                    assert cors_resp.status_code == 200
                    assert cors_resp.headers.get("access-control-allow-origin") == origin

                # Drain async log tasks and verify GET & POST /log-contest-ai
                await slim_logger.flush_and_close()
                logs_resp = await slim_client.get("/log-contest-ai")
                assert logs_resp.status_code == 200
                logs_data = logs_resp.json()
                assert logs_data["totalLogs"] == 2
                assert logs_data["uniqueGuests"] == 1
                assert logs_data["statusCounts"].get("success") == 2

                manual_log = await slim_client.post(
                    "/log-contest-ai",
                    json={
                        "sessionId": "manual-1",
                        "viewerType": "registered",
                        "userId": "u-manual",
                        "userName": "Manual Tester",
                        "message": "Hello",
                        "reply": "Hi",
                        "status": "success",
                    },
                )
                assert manual_log.status_code == 200
                assert (await slim_client.get("/log-contest-ai?viewerType=registered")).json()["totalLogs"] == 1

            # Verify background logger on server app captured success, error, and rate_limited
            await test_logger.flush_and_close()
            server_logs = (await client.get("/log-contest-ai")).json()
            assert server_logs["statusCounts"].get("success", 0) >= 1
            assert server_logs["statusCounts"].get("error", 0) >= 2
            assert server_logs["statusCounts"].get("rate_limited", 0) >= 3
            assert server_logs["uniqueRegisteredUsers"] >= 3
            assert server_logs["uniqueGuests"] >= 3

            # Failed fetch does not leak unused lock in SessionStore._locks
            fail_store = SessionStore(ttl_seconds=3600)
            try:
                await fail_store.get_or_create_session(session_id="missing-params")
                raise AssertionError("Expected ContestParamsError")
            except Exception:
                assert "missing-params" not in fail_store._locks

            print(json.dumps({"status": "ALL_TESTS_PASSED", "totalServiceCalls": len(service_calls)}))
    finally:
        await mock_http_client.aclose()


if __name__ == "__main__":
    asyncio.run(run_tests())
