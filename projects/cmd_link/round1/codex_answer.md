Implemented [link.gns](D:/develop/other/hobby/ganglion/build/cmdlink_ws/link.gns) with five modules for host transfer, keepalive, error status, device receive, and actuator watchdog.

The host alternates sequence bits, retries every three ticks for up to four sends, and gives matching ACKs priority at the deadline. The device ACKs every data arrival and uses the nine-tick retry window to distinguish duplicates from a reused sequence bit. Ten consecutive ticks without data or ping force level zero.

`system prove link.gns` proved all five networks equivalent to their rules and all ten asserts, covering request acceptance, completion signals, error status, ACKs, and actuator updates. Closed-loop verification checked 61,296 reachable states with independent frame and ACK loss. It proved in-order, exactly-once application for commands whose data arrives, ACK soundness, watchdog behavior, and a 12-tick completion bound. Direct tests also passed for ACKs on the retry and give-up deadlines.

If all four data sends are lost, the host reports `gave_up` and the command never reaches the device.