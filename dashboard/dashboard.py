# Run this dashboard from an ADMINISTRATOR terminal:
# "python -m streamlit run dashboard.py"
#
# REQUIRED: You must install Npcap on Windows: https://npcap.com/

import streamlit as st
import pandas as pd
import plotly.express as px
from scapy.all import sniff, IP, TCP, UDP
# NEW: Import tools to find interfaces and control threads
from scapy.all import get_working_ifaces
from datetime import datetime
import time
import threading
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PacketProcessor:
    """Process and analyze network packets"""

    def __init__(self):
        self.protocol_map = {
            1: 'ICMP',
            6: 'TCP',
            17: 'UDP'
        }
        self.packet_data = []
        self.start_time = datetime.now()
        self.packet_count = 0
        self.lock = threading.Lock()

    def get_protocol_name(self, protocol_num: int) -> str:
        """Convert protocol number to name"""
        return self.protocol_map.get(protocol_num, f'OTHER({protocol_num})')

    def process_packet(self, packet) -> None:
        """Process a single packet and extract relevant information"""
        try:
            if IP in packet:
                with self.lock:
                    packet_info = {
                        'timestamp': datetime.now(),
                        'source': packet[IP].src,
                        'destination': packet[IP].dst,
                        'protocol': self.get_protocol_name(packet[IP].proto),
                        'size': len(packet),
                        'time_relative': (datetime.now() - self.start_time).total_seconds()
                    }

                    # Add TCP-specific information
                    if TCP in packet:
                        packet_info.update({
                            'src_port': packet[TCP].sport,
                            'dst_port': packet[TCP].dport,
                            'tcp_flags': str(packet[TCP].flags) # NEW: Convert flags to string
                        })

                    # Add UDP-specific information
                    elif UDP in packet:
                        packet_info.update({
                            'src_port': packet[UDP].sport,
                            'dst_port': packet[UDP].dport
                        })

                    self.packet_data.append(packet_info)
                    self.packet_count += 1

                    # Keep only last 10000 packets to prevent memory issues
                    if len(self.packet_data) > 10000:
                        self.packet_data.pop(0)

        except Exception as e:
            logger.error(f"Error processing packet: {str(e)}")

    def get_dataframe(self) -> pd.DataFrame:
        """Convert packet data to pandas DataFrame"""
        with self.lock:
            # Return an empty DataFrame if no data, specifying columns
            if not self.packet_data:
                return pd.DataFrame(columns=[
                    'timestamp', 'source', 'destination', 'protocol', 
                    'size', 'time_relative', 'src_port', 'dst_port', 'tcp_flags'
                ])
            return pd.DataFrame(self.packet_data)

def create_visualizations(df: pd.DataFrame):
    """Create all dashboard visualizations"""
    
    if len(df) == 0:
        st.info("Waiting for network packets... Capture is running, but no IP packets have been seen yet.")
        return

    # Create the resample-ready dataframe at the beginning
    df_copy = df.copy()
    df_copy['timestamp'] = pd.to_datetime(df_copy['timestamp'])
    df_copy.set_index('timestamp', inplace=True)


    # --- Row 1: Protocol Pie and Packets-per-second Line ---
    col1, col2 = st.columns(2)

    with col1:
        # Protocol distribution
        protocol_counts = df['protocol'].value_counts()
        fig_protocol = px.pie(
            values=protocol_counts.values,
            names=protocol_counts.index,
            title="Protocol Distribution"
        )
        # ADDED KEY
        st.plotly_chart(fig_protocol, use_container_width=True, key="protocol_pie")

    with col2:
        # Packets timeline (Count)
        df_grouped = df_copy.resample('1S').size()
        
        fig_timeline = px.line(
            x=df_grouped.index,
            y=df_grouped.values,
            title="Packets per Second",
            labels={'x': 'Time', 'y': 'Packet Count'}
        )
        # ADDED KEY
        st.plotly_chart(fig_timeline, use_container_width=True, key="packets_timeline")

    # --- Row 2: Top IPs ---
    col3, col4 = st.columns(2)

    with col3:
        # Top source IPs
        top_sources = df['source'].value_counts().head(10)
        fig_sources = px.bar(
            x=top_sources.values,
            y=top_sources.index,
            title="Top 10 Source IP Addresses",
            labels={'x': 'Packet Count', 'y': 'Source IP'},
            orientation='h'
        )
        # ADDED KEY
        st.plotly_chart(fig_sources, use_container_width=True, key="top_sources_bar")

    with col4:
        # Top destination IPs
        top_dest = df['destination'].value_counts().head(10)
        fig_dest = px.bar(
            x=top_dest.values,
            y=top_dest.index,
            title="Top 10 Destination IP Addresses",
            labels={'x': 'Packet Count', 'y': 'Destination IP'},
            orientation='h'
        )
        # ADDED KEY
        st.plotly_chart(fig_dest, use_container_width=True, key="top_dest_bar")

    # --- NEW Row 3: Bandwidth and Top Ports ---
    st.subheader("Service & Bandwidth Details")
    col5, col6 = st.columns(2)

    with col5:
        # NEW: Top Destination Ports
        df_ports = df[df['dst_port'].notna()]
        top_ports = df_ports['dst_port'].astype(int).value_counts().head(10)
        
        fig_ports = px.bar(
            x=top_ports.values,
            y=top_ports.index.astype(str),
            title="Top 10 Destination Ports (Services)",
            labels={'x': 'Packet Count', 'y': 'Destination Port'},
            orientation='h'
        )
        # ADDED KEY
        st.plotly_chart(fig_ports, use_container_width=True, key="top_ports_bar")
        
    with col6:
        # NEW: Bandwidth timeline (Sum of Size)
        df_bw = df_copy.resample('1S')['size'].sum()
        
        fig_bw = px.line(
            x=df_bw.index,
            y=df_bw.values,
            title="Bandwidth per Second (Bytes)",
            labels={'x': 'Time', 'y': 'Bytes'}
        )
        fig_bw.update_traces(fill='tozeroy')
        # ADDED KEY
        st.plotly_chart(fig_bw, use_container_width=True, key="bandwidth_line")

    # --- NEW Row 4: Packet Size and Top Conversations ---
    st.subheader("Traffic Pattern Details")
    col7, col8 = st.columns(2)

    with col7:
        # NEW: Packet Size Distribution (Histogram)
        fig_size = px.histogram(
            df, 
            x="size", 
            nbins=50, 
            title="Packet Size Distribution"
        )
        # ADDED KEY
        st.plotly_chart(fig_size, use_container_width=True, key="size_histogram")

    with col8:
        # NEW: Top Conversations (Table)
        st.write("Top 10 Conversations (by Packet Count)")
        top_conv = df.groupby(['source', 'destination']).size().reset_index(name='packets')
        top_conv = top_conv.sort_values('packets', ascending=False).head(10)
        
        # ADDED KEY
        st.dataframe(
            top_conv, 
            use_container_width=True, 
            hide_index=True, 
            key="top_conversations_table"
        )

def start_packet_capture(iface: str):
    """Start packet capture in a separate thread"""
    processor = PacketProcessor()
    
    # NEW: Create a threading.Event to signal stopping
    stop_event = threading.Event()

    def capture_packets():
        # NEW: Pass the interface and a stop_filter to sniff
        try:
            sniff(
                iface=iface,
                prn=processor.process_packet,
                store=False,
                stop_filter=lambda p: stop_event.is_set()
            )
            logger.info("Sniffing stopped.")
        except Exception as e:
            # Handle potential permissions errors on start
            logger.error(f"Error starting sniff: {e}")
            st.error(f"Error starting capture: {e}. Did you run as Administrator?")

    capture_thread = threading.Thread(target=capture_packets, daemon=True)
    capture_thread.start()
    logger.info(f"Started packet capture thread on interface: {iface}")

    # NEW: Return the processor AND the stop event
    return processor, stop_event

# NEW: Function to get available interfaces
def get_ifaces():
    """Get a list of usable network interfaces for scapy."""
    ifaces = {}
    try:
        # get_working_interfaces() is more robust
        for iface in get_working_ifaces():
            ifaces[iface.name] = iface.description

        if not ifaces:
            st.error("No network interfaces found. Is Npcap installed?")
            return {}

    except OSError as e:
        st.error(f"Error finding interfaces: {e}")
        st.error("This usually means Npcap is not installed or not working.")
        st.error("Please install Npcap (https://npcap.com/) and restart.")
        return {}
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return {}

    return ifaces


def main():
    """Main function to run the dashboard"""
    st.set_page_config(page_title="Network Traffic Analysis", layout="wide")
    st.title("Real-time Network Traffic Analysis")

    # --- Initialize Session State ---
    if 'running' not in st.session_state:
        st.session_state.running = False
    if 'processor' not in st.session_state:
        st.session_state.processor = None
    if 'stop_event' not in st.session_state:
        st.session_state.stop_event = None
    if 'start_time' not in st.session_state:
        st.session_state.start_time = time.time()

    # --- Sidebar for Controls ---
    st.sidebar.header("Capture Controls")
    
    # Get interfaces
    available_interfaces = get_ifaces()
    
    if available_interfaces:
        # Interface selection dropdown
        iface_options = list(available_interfaces.keys())
        selected_iface = st.sidebar.selectbox(
            "Select Network Interface",
            options=iface_options,
            format_func=lambda x: f"{x} ({available_interfaces[x]})",
            disabled=st.session_state.running
        )

        # Start Button
        if st.sidebar.button("Start Capture", disabled=st.session_state.running):
            if selected_iface:
                processor, stop_event = start_packet_capture(selected_iface)
                st.session_state.processor = processor
                st.session_state.stop_event = stop_event
                st.session_state.start_time = time.time()
                st.session_state.running = True
                st.rerun()
            else:
                st.sidebar.error("Please select an interface.")

        # Stop Button
        if st.sidebar.button("Stop Capture", disabled=not st.session_state.running):
            if st.session_state.stop_event:
                st.session_state.stop_event.set() # Signal the thread to stop
            st.session_state.running = False
            # Don't reset processor, so we can see last data
            st.rerun()

    else:
        st.sidebar.error("No interfaces available to capture.")
        st.sidebar.info("Please install Npcap and run as Administrator.")

    # Refresh interval slider
    refresh_interval = st.sidebar.slider(
        "Refresh Interval (seconds)", 1, 10, 3
    )

    # --- Main Dashboard Area ---
    if st.session_state.running:
        st.success(f"Capture running on interface: **{selected_iface}**")
        
        # Get current data
        df = st.session_state.processor.get_dataframe()

        # Display metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Packets", len(df))
        with col2:
            duration = time.time() - st.session_state.start_time
            st.metric("Capture Duration", f"{duration:.2f}s")

        # Display visualizations
        create_visualizations(df)

        # Display recent packets
        st.subheader("Recent Packets (Last 20)")
        if len(df) > 0:
            display_cols = [
                'timestamp', 'source', 'destination', 'protocol', 
                'size', 'src_port', 'dst_port', 'tcp_flags'
            ]
            # Show only columns that exist in the (potentially partial) dataframe
            st.dataframe(
                df.tail(20)[[c for c in display_cols if c in df.columns]],
                use_container_width=True
            )
        
        # Auto refresh
        time.sleep(refresh_interval)
        st.rerun()

    elif st.session_state.processor is not None:
        # Show this screen if we've stopped
        st.info("Capture stopped. Showing last captured data.")
        df = st.session_state.processor.get_dataframe()
        create_visualizations(df)

    else:
        # Initial welcome screen
        st.info("Welcome! Please select a network interface and click 'Start Capture' in the sidebar.")
        st.warning("You must run this script as an **Administrator** for it to work.")

if __name__ == "__main__":
    main()