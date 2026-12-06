local obs = obslua
local hotkey
local pending
local pre_roll = 20
local post_roll = 5
local hotkey_name = "openshorts.mark_replay"
local replay_folder
local bridges = {
    {trigger = "voice", age_key = "audio_age", max_age = 3.5},
    {trigger = "chat", age_key = "event_age", max_age = 32, cooldown = 45},
    {trigger = "gameplay", age_key = "event_age", max_age = 6, cooldown = 25},
}
for _, bridge in ipairs(bridges) do
    bridge.session = ""
    bridge.request_id = ""
    bridge.state = "ready"
    bridge.status_at = 0
end
local last_capture_clock

local function warn(message)
    obs.script_log(obs.LOG_WARNING, message)
end

local function publish_status(bridge)
    if not replay_folder or bridge.session == "" then return end
    local data = obs.obs_data_create()
    obs.obs_data_set_int(data, "version", 1)
    obs.obs_data_set_string(data, "session", bridge.session)
    obs.obs_data_set_string(data, "request_id", bridge.request_id)
    obs.obs_data_set_string(data, "state", bridge.state)
    obs.obs_data_set_bool(data, "active", obs.obs_frontend_replay_buffer_active())
    obs.obs_data_save_json_safe(data, replay_folder .. "/.openshorts-" .. bridge.trigger .. "-status.json", "tmp", nil)
    obs.obs_data_release(data)
    bridge.status_at = tonumber(obs.os_gettime_ns()) / 1000000000
end

local function finish_marker(moment, state)
    local bridge = moment and moment.bridge
    if bridge and moment.session == bridge.session and moment.request_id == bridge.request_id then
        bridge.state = state
        publish_status(bridge)
    end
end

local function expire()
    obs.timer_remove(expire)
    finish_marker(pending, "failed")
    pending = nil
    warn("OBS did not finish saving the OpenShorts replay. Check the replay buffer and try again.")
end

local function save_replay()
    obs.timer_remove(save_replay)
    if not pending then return end
    if not obs.obs_frontend_replay_buffer_active() then
        finish_marker(pending, "failed")
        pending = nil
        warn("The replay buffer stopped before the OpenShorts replay could be saved.")
        return
    end
    pending.previous_path = obs.obs_frontend_get_last_replay()
    pending.save_delay = (tonumber(obs.os_gettime_ns()) - pending.started) / 1000000000
    obs.timer_add(expire, 30000)
    obs.obs_frontend_replay_buffer_save()
end

local function mark_replay(age, bridge, evidence)
    local automatic = bridge and bridge.cooldown
    if pending then
        if not (pending.bridge and pending.bridge.cooldown) or automatic or pending.save_delay then return "busy" end
        obs.timer_remove(save_replay)
        finish_marker(pending, "busy")
        pending = nil
    end
    if not obs.obs_frontend_replay_buffer_active() then
        warn("Start the OBS replay buffer before marking a moment for OpenShorts.")
        return "failed"
    end
    local clock = tonumber(obs.os_gettime_ns())
    local started = clock - age * 1000000000
    if automatic and ((bridge.last_capture_clock and clock - bridge.last_capture_clock < automatic * 1000000000)
        or (last_capture_clock and math.abs(started - last_capture_clock) < 12000000000)) then
        return "duplicate"
    end
    pending = {
        started = started,
        marked_at = os.time() - math.floor(age), pre = pre_roll, post = post_roll,
        bridge = bridge, session = bridge and bridge.session, request_id = bridge and bridge.request_id,
        evidence = evidence,
    }
    local remaining = post_roll - age
    if remaining > 0 then
        obs.timer_add(save_replay, math.ceil(remaining * 1000))
    else
        save_replay()
    end
end

local function capture(pressed)
    if pressed then mark_replay(0, nil) end
end

local function chat_evidence(request)
    local viewers = obs.obs_data_get_int(request, "chatters")
    local requests = obs.obs_data_get_int(request, "clip_requests")
    local baseline = obs.obs_data_get_double(request, "baseline")
    if viewers < 3 or viewers > 4096 or requests < 0 or requests > viewers
        or not (baseline >= 0 and baseline <= 4096) then return end
    return {chatters = viewers, clip_requests = requests, baseline = baseline}
end

local function gameplay_evidence(request)
    local event = obs.obs_data_get_string(request, "event")
    local rise = obs.obs_data_get_double(request, "audio_rise_db")
    if event == "defeat" then return {event = event, audio_rise_db = 0} end
    if event == "pursuit_impact" and rise >= 6 and rise <= 150 then
        return {event = event, audio_rise_db = rise}
    end
end

local evidence_readers = {chat = chat_evidence, gameplay = gameplay_evidence}

local function poll_bridge(bridge)
    local file = io.open(replay_folder .. "/.openshorts-" .. bridge.trigger .. "-control.json", "rb")
    if not file then
        bridge.session = ""
        return
    end
    local input = file:read(2048)
    file:close()
    if not input then return end
    local control = obs.obs_data_create_from_json(input)
    if not control then return end
    local session = obs.obs_data_get_string(control, "session")
    local expires = obs.obs_data_get_int(control, "expires_at")
    local wall = os.time()
    if obs.obs_data_get_int(control, "version") ~= 1 or not session:match("^[a-f0-9]+$")
        or #session ~= 32 or expires < wall or expires > wall + 8 then
        bridge.session = ""
        obs.obs_data_release(control)
        return
    end

    local changed = session ~= bridge.session
    if changed then
        bridge.session = session
        bridge.request_id = ""
        bridge.state = "ready"
    end
    local request = obs.obs_data_get_obj(control, "request")
    local clock = tonumber(obs.os_gettime_ns()) / 1000000000
    if request then
        local id = obs.obs_data_get_string(request, "id")
        local wall_age = wall - obs.obs_data_get_int(request, "issued_at")
        local age = obs.obs_data_get_double(request, bridge.age_key)
        if id ~= bridge.request_id and #id == 32 and id:match("^[a-f0-9]+$") and wall_age >= -1 and wall_age <= 3
            and age >= 0 and age <= bridge.max_age then
            local elapsed = clock - obs.obs_data_get_double(request, "clock")
            if elapsed < -0.2 or elapsed > 3 then elapsed = wall_age end
            bridge.request_id = id
            bridge.state = "saving"
            local reader = evidence_readers[bridge.trigger]
            local evidence = reader and reader(request)
            if reader and not evidence then
                bridge.state = "failed"
            else
                local problem = mark_replay(age + math.max(0, elapsed), bridge, evidence)
                if problem then bridge.state = problem end
            end
            changed = true
        end
        obs.obs_data_release(request)
    end
    obs.obs_data_release(control)
    if changed or clock - bridge.status_at >= 1 then publish_status(bridge) end
end

local function poll_bridges()
    for _, bridge in ipairs(bridges) do poll_bridge(bridge) end
end

local function start_bridges()
    if obs.obs_frontend_get_current_record_output_path then
        replay_folder = obs.obs_frontend_get_current_record_output_path()
        if replay_folder and replay_folder ~= "" then
            obs.timer_remove(poll_bridges)
            obs.timer_add(poll_bridges, 200)
            poll_bridges()
        end
    end
end

local function frontend_event(event)
    if event == obs.OBS_FRONTEND_EVENT_REPLAY_BUFFER_STARTED then
        start_bridges()
    elseif event == obs.OBS_FRONTEND_EVENT_REPLAY_BUFFER_STOPPED then
        obs.timer_remove(save_replay)
        obs.timer_remove(expire)
        obs.timer_remove(poll_bridges)
        finish_marker(pending, "failed")
        for _, bridge in ipairs(bridges) do publish_status(bridge) end
        pending = nil
        replay_folder = nil
    elseif event == obs.OBS_FRONTEND_EVENT_REPLAY_BUFFER_SAVED and pending and pending.save_delay then
        local path = obs.obs_frontend_get_last_replay()
        if not path or path == "" or path == pending.previous_path then return end

        local moment = pending
        pending = nil
        obs.timer_remove(expire)
        local data = obs.obs_data_create()
        obs.obs_data_set_int(data, "version", 1)
        obs.obs_data_set_int(data, "marked_at", moment.marked_at)
        obs.obs_data_set_int(data, "pre_roll", moment.pre)
        obs.obs_data_set_int(data, "post_roll", moment.post)
        obs.obs_data_set_double(data, "save_delay", moment.save_delay)
        if moment.bridge then obs.obs_data_set_string(data, "trigger", moment.bridge.trigger) end
        if moment.evidence then
            if moment.evidence.event then
                obs.obs_data_set_string(data, "event", moment.evidence.event)
                obs.obs_data_set_double(data, "audio_rise_db", moment.evidence.audio_rise_db)
            else
                obs.obs_data_set_int(data, "chatters", moment.evidence.chatters)
                obs.obs_data_set_int(data, "clip_requests", moment.evidence.clip_requests)
                obs.obs_data_set_double(data, "baseline", moment.evidence.baseline)
            end
        end
        local written = obs.obs_data_save_json_safe(data, path .. ".openshorts-replay.json", "tmp", nil)
        obs.obs_data_release(data)
        finish_marker(moment, written and "saved" or "failed")
        if written then
            last_capture_clock = moment.started
            if moment.bridge and moment.bridge.cooldown then
                moment.bridge.last_capture_clock = tonumber(obs.os_gettime_ns())
            end
        end
        if not written then
            warn("OBS saved the replay but could not write the OpenShorts marker beside it.")
        end
    end
end

function script_description()
    return "Mark an OBS replay with the OpenShorts hotkey or arm voice, Twitch chat, and gameplay markers in Live Replays. Set the OBS recording path to the replay folder shown there."
end

function script_defaults(settings)
    obs.obs_data_set_default_int(settings, "pre_roll", 20)
    obs.obs_data_set_default_int(settings, "post_roll", 5)
end

function script_properties()
    local properties = obs.obs_properties_create()
    obs.obs_properties_add_int(properties, "pre_roll", "Seconds before the marker", 5, 120, 1)
    obs.obs_properties_add_int(properties, "post_roll", "Seconds after the marker", 0, 30, 1)
    obs.obs_properties_add_button(properties, "capture", "Mark replay now", function()
        capture(true)
        return false
    end)
    return properties
end

function script_update(settings)
    pre_roll = obs.obs_data_get_int(settings, "pre_roll")
    post_roll = obs.obs_data_get_int(settings, "post_roll")
end

function script_load(settings)
    if not obs.obs_frontend_get_last_replay then
        warn("The OpenShorts replay script requires OBS Studio 29 or later.")
        return
    end
    hotkey = obs.obs_hotkey_register_frontend(hotkey_name, "OpenShorts: Mark replay", capture)
    local keys = obs.obs_data_get_array(settings, hotkey_name)
    obs.obs_hotkey_load(hotkey, keys)
    obs.obs_data_array_release(keys)
    obs.obs_frontend_add_event_callback(frontend_event)
    if obs.obs_frontend_replay_buffer_active() then start_bridges() end
end

function script_save(settings)
    if not hotkey then return end
    local keys = obs.obs_hotkey_save(hotkey)
    obs.obs_data_set_array(settings, hotkey_name, keys)
    obs.obs_data_array_release(keys)
end

function script_unload()
    if not hotkey then return end
    obs.timer_remove(save_replay)
    obs.timer_remove(expire)
    obs.timer_remove(poll_bridges)
    obs.obs_frontend_remove_event_callback(frontend_event)
    obs.obs_hotkey_unregister(capture)
end
