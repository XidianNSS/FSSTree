run_all() {
    # $1: device, $2: log suffix
    sed -i "s/\"DEVICE\": *\"[^\"]*\"/\"DEVICE\": \"$1\"/" /home/nssx/PycharmProjects/dcy/mpctensorlib/.NssMPClib/config.json
    python3 p1.py &
    python3 p2.py &
    python3 p0.py >> logs/$2.log 2>&1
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

echo "===== LAN (RTT: 0.07ms, 10Gbps) ====="
set_net 0.02ms 10240mbit

run_all cuda synthetic_comparison_mark

clear_net

echo "运行结束，日志已保存到 logs/ 目录下"
