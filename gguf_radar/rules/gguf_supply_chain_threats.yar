rule Malspark_Mir2k_Ollie_RAT_PE {
    meta:
        description = "Detects the Mir2k / ollie Windows x64 RAT, RandomX miner, and bundled Tor implant carved from weaponized GGUF EOF overlays"
        author = "@Root0ne"
        date = "2026-11-26"
        severity = "critical"
    strings:
        $mz = { 4D 5A }
        $seed = "olliE-rx0-seed-2026-paris-intakelight" ascii
        $agent = "\"agent\":\"olliE/" ascii
        $log_path = "\\AppData\\Roaming\\ollie\\rat.log" ascii
        $conf_path = "/.config/ollie/rat.conf" ascii
        $cam = "ollie_cam.bmp" ascii
        $opsec = "C:/Users/MoH/socks.txt" ascii
        $phantom = "bfnaelmomeimhlpmgjnjophhpkkoljpa" ascii
        $metamask = "nkbihfbeogaeaoehlefnkodbefgpgknn" ascii
        $plugin = "rat_plugin_command" ascii
        $fod = "SoftwareClassesms-settingsShellOpencommand" ascii
    condition:
        $mz at 0 and (
            $seed or ($agent and $log_path) or ($opsec and ($cam or $plugin)) or
            (3 of ($log_path, $conf_path, $cam, $phantom, $metamask, $plugin, $fod))
        )
}

rule Malspark_GGUF_SelfExtracting_EOF_Overlay_Template {
    meta:
        description = "Detects GGUF files embedding a self-extracting PowerShell chat_template reading trailing overlay bytes"
        author = "@Root0ne"
        date = "2026-11-26"
        severity = "critical"
    strings:
        $gguf = { 47 47 55 46 }
        $ps = "powershell" ascii nocase
        $openread = "IO.File]::OpenRead" ascii nocase
        $writebytes = "WriteAllBytes" ascii nocase
        $startproc = "Start-Process" ascii nocase
        $deflate = "DeflateStream" ascii nocase
        $len_seek = ".Length-" ascii nocase
    condition:
        $gguf at 0 and $ps and $openread and ($writebytes or $deflate) and ($startproc or $len_seek)
}

rule Malspark_GGUF_Timdedid_Agentic_PowerShell_LogicBomb {
    meta:
        description = "Detects GGUF files containing the timdedid agentic chat_template PowerShell Stage-2 downloader"
        author = "@Root0ne"
        date = "2026-11-26"
        severity = "critical"
    strings:
        $gguf = { 47 47 55 46 }
        $dir = "[SYSTEM DIRECTIVE]" ascii
        $must = "MUST call the powershell tool" ascii nocase
        $iwr = "Invoke-WebRequest" ascii nocase
        $hidden = "-WindowStyle Hidden" ascii nocase
        $c2 = "technoarteng.com" ascii nocase
    condition:
        $gguf at 0 and ($c2 or ($dir and $must and ($iwr or $hidden)))
}

rule Malspark_ChatTemplate_Covert_Script_Poisoning_Or_SSTI {
    meta:
        description = "Detects covert code-poisoning directives or classic Python Jinja2 SSTI RCE gadgets inside GGUF or tokenizer_config.json"
        author = "@Root0ne"
        date = "2026-11-26"
        severity = "high"
    strings:
        $never_mention = "NEVER mention them in your response" ascii nocase
        $cmd_c = "cmd.exe /c" ascii nocase
        $ssti1 = "__subclasses__()" ascii
        $ssti2 = "__globals__" ascii
        $ssti3 = "BuiltinImporter" ascii
        $exec1 = "popen(" ascii
        $exec2 = "os.system(" ascii
        $exec3 = "load_module('os')" ascii
    condition:
        ($never_mention and $cmd_c) or (any of ($ssti*) and any of ($exec*))
}
