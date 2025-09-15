run_all() {
    # $1: device, $2: log suffix
    sed -i "s/\"DEVICE\": *\"[^\"]*\"/\"DEVICE\": \"$1\"/" /home/nssx/PycharmProjects/dcy/mpctensorlib/.NssMPClib/config.json
    python3 p1.py >> logs/p1_$2.log 2>&1 &
    python3 p2.py >> logs/p2_$2.log 2>&1 &
    python3 p0.py >> logs/p0_$2.log 2>&1
    wait
}

set_net() {
    # $1: delay, $2: rate
    sudo tc qdisc add dev lo root netem delay $1 rate $2
}

clear_net() {
    sudo tc qdisc del dev lo root
}


# 创建 logs 目录（如果不存在）
mkdir -p logs

clear_net

echo "===== LAN (RTT: 0.1ms, 1Gbps) ====="
set_net 0.05ms 1024mbit
run_all cuda cuda_lan
run_all cpu cpu_lan
clear_net

echo "===== MAN (RTT: 6ms, 100Mbps) ====="
set_net 3ms 100mbit
run_all cuda cuda_man
run_all cpu cpu_man
clear_net

echo "===== WAN (RTT: 80ms, 40Mbps) ====="
set_net 40ms 40mbit
run_all cuda cuda_wan
run_all cpu cpu_wan
clear_net

echo "===== PIKA LAN (RTT: 0.2ms, 10Gbps) ====="
set_net 0.1ms 10240mbit
run_all cuda cuda_pika_lan
run_all cpu cpu_pika_lan
clear_net

echo "===== PIKA WAN (RTT: 70ms, 100Mbps) ====="
set_net 35ms 100mbit
run_all cuda cuda_pika_wan
run_all cpu cpu_pika_wan
clear_net

echo "运行结束，日志已保存到 logs/ 目录下的 *_lan.log, *_man.log, *_wan.log"
